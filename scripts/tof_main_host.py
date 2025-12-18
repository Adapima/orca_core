#!/usr/bin/env python3
"""
Hardened MaixSense TOF host example

Improvements over the wiki example:
- safer serial open with retries
- explicit protocol constants and checks (guard negative/oversized lengths)
- configurable payload dtype (uint8 or uint16)
- logging instead of bare prints, small parser function with unit-testable behavior
- head/len/checksum/tail validation and max frame length guard

Usage:
    python3 tof_main_host.py --port /dev/ttyUSB0

Adjust `--dtype` to `uint16` if your payload is 16-bit depth.

python3 tof_main_host.py --port /dev/ttyUSB0 --calib-file calib_depth.npz

"""
from __future__ import annotations

import argparse
import logging
import queue
import struct
import threading
import time
from typing import List, Tuple

import numpy as np
import serial
import cv2
from serial.tools import list_ports
from typing import Tuple

# Protocol constants (keep in sync with device firmware)
FRAME_HEAD = b"\x00\xFF"
ENDIAN = "<"  # change to '>' if device is big-endian
ALLOWED_TAILS = (0xCC, 0xDD)
HEAD_LEN = 2
LEN_LEN = 2
HEADER_PAD = 16  # protocol-specific header pad included in dataLen
CHECKSUM_LEN = 1
TAIL_LEN = 1

# Limits
RAW_QUEUE_MAXSIZE = 50
FRAME_QUEUE_MAXSIZE = 10
MAX_FRAME_LEN = 1024 * 32  # sanity cap on frame length


def parse_frames_from_buffer(buf: bytearray, endian: str = ENDIAN) -> Tuple[List[Tuple[int, int, bytes]], bytearray]:
    """
    Parse as many complete frames from `buf` as possible.

    Returns a list of (resR, resC, payload) tuples and the leftover buffer.
    This function is pure buffer parsing and easy to unit-test.
    """
    frames = []
    mv = memoryview(buf)
    i = 0
    while True:
        idx = buf.find(FRAME_HEAD, i)
        if idx < 0:
            break
        # need at least head + len
        if len(buf) - idx < HEAD_LEN + LEN_LEN:
            break
        # read dataLen
        try:
            dataLen = struct.unpack(endian + "H", mv[idx + HEAD_LEN: idx + HEAD_LEN + LEN_LEN])[0]
        except struct.error:
            break

        # minimal sanity check
        if dataLen < HEADER_PAD:
            # malformed — skip this header and continue searching
            i = idx + 1
            continue

        # frameLen = head(2) + len(2) + dataLen + checksum(1) + tail(1)
        frameLen = HEAD_LEN + LEN_LEN + dataLen + CHECKSUM_LEN + TAIL_LEN
        if frameLen > MAX_FRAME_LEN:
            # suspicious, skip this header
            i = idx + 1
            continue

        if len(buf) - idx < frameLen:
            # wait for more bytes
            break

        frame = bytes(mv[idx: idx + frameLen])

        checksum_byte = frame[-2]
        frame_tail = frame[-1]
        calc_sum = sum(frame[:-2]) & 0xFF
        if frame_tail not in ALLOWED_TAILS or checksum_byte != calc_sum:
            # invalid frame: skip this header and continue
            i = idx + 1
            continue

        # parse resolution and payload
        try:
            resR = frame[14]
            resC = frame[15]
            frameid = struct.unpack(endian + "H", frame[16:18])[0]
        except Exception:
            i = idx + 1
            continue

        frameDataLen = dataLen - HEADER_PAD
        data_start = 20
        data_end = data_start + frameDataLen
        if data_end > len(frame) - 2:
            i = idx + 1
            continue

        payload = frame[data_start:data_end]
        frames.append((resR, resC, payload))

        # consume this frame
        i = idx + frameLen

    # leftover
    leftover = bytearray(buf[i:]) if i < len(buf) else bytearray()
    return frames, leftover


def payload_to_depth(resR: int, resC: int, payload: bytes) -> Tuple[np.ndarray, str]:
    """Convert raw payload bytes into a 2D depth array and return dtype kind.

    Returns (depth_array, kind) where kind is 'uint8' or 'uint16'.
    """
    if len(payload) == resR * resC:
        depth = np.frombuffer(payload, dtype=np.uint8).reshape((resR, resC))
        return depth, 'uint8'
    elif len(payload) == resR * resC * 2:
        # assume little-endian 16-bit values
        depth = np.frombuffer(payload, dtype=np.uint16).reshape((resR, resC))
        return depth, 'uint16'
    else:
        # fallback: try uint8 reshape if possible
        try:
            depth = np.frombuffer(payload, dtype=np.uint8)
            depth = depth.reshape((resR, resC))
            return depth, 'uint8'
        except Exception:
            raise ValueError(f"Unexpected payload size: {len(payload)} for resolution {resR}x{resC}")


def depth_to_points(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float, depth_scale: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    """Convert depth image to Nx3 point cloud (meters) and return mask of valid points.

    depth: 2D array with raw depth values (uint8 or uint16). If units are millimeters,
    set depth_scale=1000.0 to get meters.
    Returns (points, valid_mask) where points is (N,3) float32 and valid_mask is boolean 2D.
    """
    h, w = depth.shape
    i, j = np.indices((h, w))
    z = depth.astype(np.float32) / depth_scale
    x = (j - cx) * z / fx
    y = (i - cy) * z / fy
    valid = z > 0
    pts = np.stack((x[valid], y[valid], z[valid]), axis=-1)
    return pts, valid


def raw_depth_to_meters(depth: np.ndarray, calib_coefs) -> np.ndarray:
    """Convert raw depth values to meters using polynomial coefficients (if given).

    calib_coefs should be in the numpy.polyval format (highest degree first).
    If calib_coefs is None, assume depth are millimeters and divide by 1000.
    """
    if calib_coefs is None:
        return depth.astype(np.float32) / 1000.0

    d = depth.astype(np.float32)
    coefs = np.asarray(calib_coefs)

    # Global polynomial case: 1-D coefficients
    if coefs.ndim == 1:
        flat = np.polyval(coefs, d.flatten())
        return flat.reshape(d.shape).astype(np.float32)

    # Per-pixel polynomial case: shape (deg+1, H, W)
    if coefs.ndim == 3:
        deg_plus_1, Hc, Wc = coefs.shape
        if (Hc, Wc) != d.shape:
            raise ValueError(f"Calibration per-pixel shape {(Hc,Wc)} doesn't match depth shape {d.shape}")
        deg = deg_plus_1 - 1
        out = np.zeros_like(d, dtype=np.float32)
        # evaluate polynomial per pixel
        for i in range(deg_plus_1):
            power = deg - i
            c = coefs[i].astype(np.float32)
            if power == 0:
                out += c
            else:
                out += c * (d ** power)
        return out.astype(np.float32)

    raise ValueError('Unsupported calib_coefs format')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="/dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--autodetect", action="store_true",
                        help="Autodetect SIPEED device and use its control/data ports")
    parser.add_argument("--control-port", default=None,
                        help="Explicit control port to send AT commands to (when device has separate control interface)")
    parser.add_argument("--debug", action="store_true", help="Enable verbose debug output (raw reads, header detection)")
    parser.add_argument("--calib", default=None,
                        help=("Calibration points list mapping raw->cm, format: "
                              """43:10,69:20,81:30 (raw:value_in_cm)"""))
    parser.add_argument("--calib-file", default=None,
                        help="Path to a calibration .npz file produced by calibrate_depth.py")
    parser.add_argument("--timeout", type=float, default=0.05)
    parser.add_argument("--dtype", choices=["uint8", "uint16"], default="uint8",
                        help="set payload dtype; change to uint16 if device sends 16-bit depth")
    parser.add_argument("--center-debug", action="store_true",
                        help="Print a concise per-frame center value: raw and calibrated(cm)")
    parser.add_argument("--endian", choices=["<", ">"], default=ENDIAN)
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s: %(message)s")
    log = logging.getLogger("tof-host")

    raw_queue = queue.Queue(maxsize=RAW_QUEUE_MAXSIZE)
    frame_queue = queue.Queue(maxsize=FRAME_QUEUE_MAXSIZE)
    stop_event = threading.Event()
    last_frame_ts_lock = threading.Lock()
    last_frame_ts = time.time()

    control_port = args.control_port
    data_port = args.port

    if args.autodetect:
        # find SIPEED/FTDI ports and group by serial number
        ports = list(list_ports.comports())
        groups = {}
        for p in ports:
            key = p.serial_number or (p.device)
            groups.setdefault(key, []).append(p)

        found = False
        for key, plist in groups.items():
            # prefer groups with >1 interface (FTDI multi-interface)
            dev_names = [p.device for p in plist]
            # try to find a control port that responds to AT
            for p in plist:
                for baud in (921600, 115200, 230400, 460800):
                    try:
                        s = serial.Serial(p.device, baud, timeout=0.3)
                    except Exception:
                        continue
                    try:
                        s.reset_input_buffer(); s.reset_output_buffer()
                        s.write(b'AT\r')
                        time.sleep(0.15)
                        r = s.read(256)
                        if b'OK' in r:
                            control_port = p.device
                            # choose data port: any other device in same group
                            others = [q.device for q in plist if q.device != p.device]
                            data_port = others[0] if others else p.device
                            found = True
                            s.close()
                            break
                    finally:
                        try:
                            s.close()
                        except Exception:
                            pass
                if found:
                    break
            if found:
                break

        if not found:
            log.info("Autodetect: no control port responding to AT; falling back to provided --port %s", args.port)
            data_port = args.port
            control_port = None
        else:
            log.info("Autodetect: control=%s data=%s", control_port, data_port)

    # if autodetect found a control port, or user provided one explicitly,
    # send AT commands there to start streaming
    if control_port:
        for baud in (921600, 115200, 230400, 460800):
            try:
                sc = serial.Serial(control_port, baud, timeout=0.3)
            except Exception:
                continue
            try:
                sc.reset_input_buffer(); sc.reset_output_buffer()
                sc.write(b'AT+FPS=19\r')
                time.sleep(0.05)
                sc.write(b'AT+DISP=2\r')
                time.sleep(0.05)
                # read any echo
                _ = sc.read(256)
                if args.debug:
                    try:
                        import binascii
                        print('control-port', control_port, 'baud', baud, 'echo:', binascii.hexlify(_))
                    except Exception:
                        pass
            finally:
                try:
                    sc.close()
                except Exception:
                    pass

    # override args.port to the selected data_port for the rest of logic
    args.port = data_port

    # Calibration: either parse inline points or load a .npz produced by calibrate_depth.py
    calib_coefs = None
    calib_mode = None
    if args.calib_file:
        try:
            npz = np.load(args.calib_file)
            # prefer per-pixel coefficients if present
            if 'coefs_per_pixel' in npz:
                calib_coefs = npz['coefs_per_pixel']
                calib_mode = 'per_pixel'
            elif 'coefs_global' in npz:
                calib_coefs = npz['coefs_global']
                calib_mode = 'global'
            elif 'coefs_global' in npz.files:
                calib_coefs = npz['coefs_global']
                calib_mode = 'global'
            else:
                # try common keys
                for k in ('coefs', 'coefs_global', 'coefs_per_pixel'):
                    if k in npz:
                        calib_coefs = npz[k]
                        break
            if calib_coefs is not None:
                log.info('Loaded calibration from %s mode=%s', args.calib_file, calib_mode or 'unknown')
            else:
                log.error('No calibration coefficients found in %s', args.calib_file)
        except Exception:
            log.exception('Failed to load calibration file %s', args.calib_file)
    elif args.calib:
        try:
            pairs = [p.strip() for p in args.calib.split(',') if p.strip()]
            raws = []
            dmeters = []
            for p in pairs:
                r, d = p.split(':')
                raws.append(float(r))
                # input distances provided in cm -> convert to meters
                dmeters.append(float(d) / 100.0)
            if len(raws) >= 2:
                # fit quadratic (degree 2) if 3+ points, else linear (deg1)
                deg = 2 if len(raws) >= 3 else 1
                calib_coefs = np.polyfit(raws, dmeters, deg)
                calib_mode = 'global'
                log.info('Calibration fitted degree=%d coefs=%s', deg, calib_coefs)
            else:
                log.error('Need at least 2 calibration points in --calib')
        except Exception:
            log.exception('Failed to parse --calib')

    # Helper: probe a port briefly to see if FRAME_HEAD appears
    def _peek_for_frame(port_name: str, baud: int = None, timeout: float = 0.2) -> bool:
        if baud is None:
            baud = args.baud
        try:
            s = serial.Serial(port_name, baud, timeout=timeout)
        except Exception:
            return False
        try:
            try:
                s.reset_input_buffer(); s.reset_output_buffer()
            except Exception:
                pass
            # small read window
            t0 = time.time()
            buf = bytearray()
            while time.time() - t0 < timeout:
                chunk = s.read(1024)
                if chunk:
                    buf += chunk
                else:
                    time.sleep(0.01)
            if args.debug:
                try:
                    import binascii
                    print('peek', port_name, 'got', len(buf), 'bytes', binascii.hexlify(buf[:128]))
                except Exception:
                    pass
            return buf.find(FRAME_HEAD) >= 0
        finally:
            try:
                s.close()
            except Exception:
                pass

    # If a control port is provided and a data port is set, probe both to see
    # which one actually streams frames. Prefer the one that shows FRAME_HEAD.
    if control_port and args.port:
        try:
            # give device a moment to start streaming after AT commands
            time.sleep(0.05)
            ctrl_has = _peek_for_frame(control_port, baud=args.baud, timeout=0.25)
            data_has = _peek_for_frame(args.port, baud=args.baud, timeout=0.25)
            if ctrl_has and not data_has:
                log.info('Frames observed on control port %s — using it as data port', control_port)
                args.port = control_port
            elif data_has and not ctrl_has:
                log.info('Frames observed on data port %s — using it', args.port)
            elif ctrl_has and data_has:
                log.info('Both ports have frames; using configured data port %s', args.port)
            else:
                log.info('No frames observed on either port during probe; continuing with %s', args.port)
        except Exception:
            log.debug('Exception during port probing', exc_info=True)

    # Some boards only start streaming after the host toggles DTR/RTS or
    # when the serial port is opened in a particular sequence. Handle the
    # plug-before-run case by toggling DTR/RTS and retrying a few times if
    # no data is observed immediately.
    def _attempt_wakeup(serial_obj, tries=3):
        for i in range(tries):
            try:
                # toggle DTR/RTS
                try:
                    serial_obj.dtr = False
                    serial_obj.rts = False
                except Exception:
                    pass
                time.sleep(0.05)
                try:
                    serial_obj.dtr = True
                    serial_obj.rts = True
                except Exception:
                    pass
                # flush and try a short read
                try:
                    serial_obj.reset_input_buffer()
                    serial_obj.reset_output_buffer()
                except Exception:
                    pass
                time.sleep(0.05)
                data = serial_obj.read(256)
                if data:
                    log.info("Received %d bytes after wakeup toggle", len(data))
                    return True
            except Exception:
                log.debug("wakeup attempt %d failed", i + 1)
            # if nothing, sleep and retry
            time.sleep(0.1)
        return False

    # open serial with basic retry and optional reopen loop to handle
    # "plugged before run" or flaky device behavior.
    def open_serial_with_retries(max_cycles=5, open_attempts=3):
        for cycle in range(max_cycles):
            ser_obj = None
            for attempt in range(open_attempts):
                try:
                    ser_obj = serial.Serial(args.port, args.baud, timeout=args.timeout)
                    break
                except Exception as e:
                    log.warning("Serial open failed (%s), attempt %d/%d", e, attempt + 1, open_attempts)
                    time.sleep(0.5)
            if ser_obj is None:
                log.error("Failed to open serial port %s (cycle %d/%d)", args.port, cycle + 1, max_cycles)
                time.sleep(0.5)
                continue

            # quick wakeup toggle and short read to detect if device is responsive
            _attempt_wakeup(ser_obj, tries=3)
            # Send AT commands early to request the device enable binary streaming.
            try:
                ser_obj.write(b"AT+FPS=19\r")
                time.sleep(0.02)
                ser_obj.write(b"AT+DISP=2\r")
                time.sleep(0.02)
            except Exception:
                log.debug("Failed to write AT commands during open_serial_with_retries")
            try:
                ser_obj.reset_input_buffer()
            except Exception:
                pass
            # wait briefly and check for incoming bytes
            time.sleep(0.05)
            try:
                avail = ser_obj.in_waiting
            except Exception:
                avail = 0

            if avail and avail > 0:
                log.info("Serial port %s has %d bytes waiting", args.port, avail)
                return ser_obj

            # try a short read to see if anything comes
            try:
                b = ser_obj.read(256)
            except Exception:
                b = b""
            if b:
                log.info("Read %d bytes after open", len(b))
                return ser_obj

            # nothing observed — close and retry cycle (sometimes reopening helps)
            try:
                ser_obj.close()
            except Exception:
                pass
            log.info("No data observed, will retry opening the port (cycle %d/%d)", cycle + 1, max_cycles)
            time.sleep(0.2)

        return None

    ser = open_serial_with_retries(max_cycles=6, open_attempts=3)
    if ser is None:
        # If opening the chosen data port failed, but a control port was
        # provided, try the control port as a fallback data port. This
        # handles devices that stream on the same port used for AT.
        if control_port and control_port != args.port:
            log.info("Primary data port %s failed; trying control port %s as data port", args.port, control_port)
            backup_port = args.port
            args.port = control_port
            ser = open_serial_with_retries(max_cycles=4, open_attempts=2)
            if ser is None:
                log.error("Fallback control port also failed; aborting")
                args.port = backup_port
                return
            else:
                log.info("Using control port %s as data port", control_port)
        else:
            log.error("Failed to open and detect data on serial port %s", args.port)
            return

    # ensure device sees AT commands after a wakeup
    _attempt_wakeup(ser, tries=4)
    try:
        ser.write(b"AT+FPS=19\r")
        time.sleep(0.05)
        ser.write(b"AT+DISP=2\r")  # USB display only
        time.sleep(0.05)
    except Exception:
        log.exception("Failed to write AT commands (continuing)")


    def reader_thread():
        while not stop_event.is_set():
            try:
                n = ser.in_waiting
            except Exception:
                break
            if not n:
                try:
                    data = ser.read(256)
                except Exception:
                    break
            else:
                try:
                    data = ser.read(min(4096, n))
                except Exception:
                    break

            if not data:
                time.sleep(0.001)
                continue
            if args.debug:
                try:
                    import binascii
                    print('DEBUG: read chunk len', len(data), 'hex', binascii.hexlify(data[:128]))
                except Exception:
                    pass

            try:
                while raw_queue.full():
                    try:
                        raw_queue.get_nowait()
                    except queue.Empty:
                        break
                raw_queue.put_nowait(data)
            except Exception:
                time.sleep(0.001)
                continue


    def relay_thread():
        buf = bytearray()
        last_frameid = -1
        while not stop_event.is_set() or not raw_queue.empty():
            try:
                chunk = raw_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            buf += chunk

            # parse frames
            frames, buf = parse_frames_from_buffer(buf, endian=args.endian)
            for resR, resC, payload in frames:
                # update last received frame timestamp
                try:
                    with last_frame_ts_lock:
                        last_frame_ts = time.time()
                except Exception:
                    pass
                # drop duplicate/frame flow control
                try:
                    frame_queue.put_nowait((resR, resC, payload))
                except queue.Full:
                    # drop frame if queue full
                    continue


    def processor_thread():
        cv2.namedWindow("frame", cv2.WINDOW_AUTOSIZE)
        last_print = time.time()
        interval_count = 0
        while not stop_event.is_set() or not frame_queue.empty():
            try:
                res = frame_queue.get(timeout=0.1)
            except queue.Empty:
                now = time.time()
                if now - last_print >= 5.0:
                    elapsed = now - last_print
                    fps = interval_count / elapsed if elapsed > 0 else 0.0
                    log.info("FPS: %.2f (%d frames in %.2fs)", fps, interval_count, elapsed)
                    last_print = now
                    interval_count = 0
                continue

            try:
                resR, resC, payload = res
            except Exception:
                continue

            try:
                # Convert payload to depth array and prepare visualization
                depth, kind = payload_to_depth(resR, resC, payload)
                if kind == 'uint16':
                    # scale 16-bit to 8-bit for display (avoid division by zero)
                    m = depth.max() if depth.max() > 0 else 1
                    img_vis = (depth.astype(np.float32) / float(m) * 255.0).astype(np.uint8)
                else:
                    img_vis = depth.astype(np.uint8)

                color_img = cv2.applyColorMap(img_vis, cv2.COLORMAP_MAGMA)
                cv2.imshow("frame", color_img)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    stop_event.set()
                    break
            except Exception:
                log.exception("Failed to decode/display frame")
                continue

            # Print center depth and a sample 3D point (if intrinsics known)
            try:
                cy, cx = resR / 2.0, resC / 2.0
                z_center_raw = float(depth[int(cy), int(cx)])

                # convert raw depth to meters, using calibration if provided
                depth_m = raw_depth_to_meters(depth, calib_coefs)
                try:
                    z_center_m = float(depth_m[int(cy), int(cx)])
                    z_center_cm = z_center_m * 100.0
                    log.info("center depth: raw=%s (%s), calibrated=%.2f cm", z_center_raw, kind, z_center_cm)
                    if args.center_debug:
                        # concise machine-friendly print for quick verification
                        print(f"CENTER,raw={z_center_raw},kind={kind},cm={z_center_cm:.2f}")
                except Exception:
                    log.info("center depth (raw): %s (%s) -- calibration unavailable", z_center_raw, kind)
                    if args.center_debug:
                        print(f"CENTER,raw={z_center_raw},kind={kind},cm=NA")

                # example intrinsics from Maix wiki — replace with accurate values if available
                fx, fy, c_x, c_y = 226.5, 227.8, 163.7, 123.3
                pts, valid = depth_to_points((depth_m * 1000.0).astype(np.float32), fx, fy, c_x, c_y, depth_scale=1000.0)
                log.info("points count: %d", pts.shape[0])
                if pts.shape[0] > 0:
                    # sample a middle point from the point list
                    sample = pts[pts.shape[0] // 2]
                    log.info("sample point (m): %.3f %.3f %.3f", sample[0], sample[1], sample[2])
            except Exception:
                log.exception("Failed to compute point cloud or center depth")

            interval_count += 1
            # update last frame timestamp for watchdog
            try:
                with last_frame_ts_lock:
                    last_frame_ts = time.time()
            except Exception:
                pass
            now = time.time()
            if now - last_print >= 5.0:
                elapsed = now - last_print
                fps = interval_count / elapsed if elapsed > 0 else 0.0
                log.info("FPS: %.2f (%d frames in %.2fs)", fps, interval_count, elapsed)
                last_print = now
                interval_count = 0

        cv2.destroyAllWindows()


    t_reader = threading.Thread(target=reader_thread, name="serial-reader", daemon=True)
    t_relay = threading.Thread(target=relay_thread, name="serial-relay", daemon=True)
    t_processor = threading.Thread(target=processor_thread, name="frame-processor", daemon=True)

    def watchdog_thread():
        """If no frames have been received for some time, resend AT on control port."""
        RESEND_INTERVAL = 2.0
        while not stop_event.is_set():
            time.sleep(1.0)
            try:
                with last_frame_ts_lock:
                    age = time.time() - last_frame_ts
            except Exception:
                age = 9999
            if age > RESEND_INTERVAL and control_port:
                try:
                    if args.debug:
                        print('WATCHDOG: no frames for', age, 's — resending AT on', control_port)
                    sc = serial.Serial(control_port, args.baud, timeout=0.2)
                    try:
                        sc.reset_input_buffer(); sc.reset_output_buffer()
                    except Exception:
                        pass
                    try:
                        sc.write(b'AT+FPS=19\r')
                        time.sleep(0.02)
                        sc.write(b'AT+DISP=2\r')
                        time.sleep(0.02)
                    except Exception:
                        pass
                    try:
                        sc.close()
                    except Exception:
                        pass
                except Exception:
                    if args.debug:
                        print('WATCHDOG: failed to open control port', control_port)

    t_watchdog = threading.Thread(target=watchdog_thread, name="watchdog", daemon=True)

    t_reader.start()
    t_relay.start()
    t_processor.start()
    t_watchdog.start()

    try:
        while not stop_event.is_set():
            time.sleep(0.1)
    except KeyboardInterrupt:
        stop_event.set()
    finally:
        stop_event.set()
        t_reader.join(timeout=1.0)
        t_relay.join(timeout=1.0)
        t_processor.join(timeout=1.0)
        try:
            ser.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
