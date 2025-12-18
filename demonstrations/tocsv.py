import argparse
import os
import sys
import numpy as np


def default_column_names(ncols: int):
	"""Return column names A,B,C,..Z,AA,AB... for up to many columns."""
	names = []
	alphabet = [chr(i) for i in range(ord("A"), ord("Z") + 1)]
	i = 0
	while len(names) < ncols:
		if i < 26:
			names.append(alphabet[i])
		else:
			a = alphabet[(i // 26) - 1]
			b = alphabet[i % 26]
			names.append(a + b)
		i += 1
	return names[:ncols]


def write_csv(arr: np.ndarray, out: str, use_pandas=True):
	os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
	arr = np.asarray(arr)
	# Handle 0-d arrays or object arrays that store nested lists/arrays
	if arr.ndim == 0:
		try:
			val = arr.item()
		except Exception:
			val = arr
		# val may be a nested ndarray / list
		arr = np.asarray(val)

	# If object dtype and 1D, try to stack nested rows
	if arr.dtype == object and arr.ndim == 1:
		# If each element is an array-like with equal lengths, stack them
		try:
			if all(hasattr(x, "__len__") for x in arr):
				arr = np.vstack(arr)
		except Exception:
			# leave as-is, will be coerced later
			pass

	if arr.ndim == 1:
		arr = arr.reshape(-1, 1)
	# Ensure arr is at least 2D now
	if arr.ndim < 2:
		arr = np.atleast_2d(arr)
	# If more than 2D, flatten trailing dims into columns
	if arr.ndim > 2:
		try:
			arr = arr.reshape(arr.shape[0], -1)
		except Exception:
			# As a last resort, flatten everything
			arr = arr.reshape(-1, 1)

	ncols = arr.shape[1]
	headers = default_column_names(ncols)
	if use_pandas:
		try:
			import pandas as pd
			df = pd.DataFrame(arr, columns=headers)
			df.to_csv(out, index=False)
			return True
		except Exception:
			pass
	header_str = ",".join(headers)
	try:
		np.savetxt(out, arr, delimiter=",", header=header_str, comments="", fmt="%s")
		return True
	except Exception as e:
		print(f"Failed to write CSV using numpy: {e}", file=sys.stderr)
		return False


def main():
	parser = argparse.ArgumentParser(description="Convert a numpy array file to CSV")
	parser.add_argument("input", nargs="?", default="demo_0003/frame_0077/joint_positions.npy", help="path to numpy .npy file")
	parser.add_argument("output", nargs="?", default="joint.csv", help="output CSV path (relative or absolute)")
	parser.add_argument("--no-pandas", action="store_true", help="force not to use pandas even if available")
	args = parser.parse_args()
	input_path = args.input
	output_path = args.output
	if not os.path.exists(input_path):
		print(f"Input file does not exist: {input_path}", file=sys.stderr)
		sys.exit(2)
	try:
		arr = np.load(input_path, allow_pickle=True)
	except Exception as e:
		print(f"Failed to load input file {input_path}: {e}", file=sys.stderr)
		sys.exit(3)
	print("Loaded array:")
	try:
		print(type(arr), getattr(arr, "dtype", None), getattr(arr, "shape", None))
		if hasattr(arr, "__getitem__"):
			sample = arr[:min(5, len(arr))]
			print("Sample:")
			print(sample)
	except Exception:
		pass
	use_pandas = (not args.no_pandas)
	ok = write_csv(arr, output_path, use_pandas=use_pandas)
	if not ok:
		print("Failed to create CSV output.", file=sys.stderr)
		sys.exit(4)
	print(f"Made CSV -> {output_path}")


if __name__ == "__main__":
	main()