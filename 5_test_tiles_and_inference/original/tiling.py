import rasterio
from rasterio.plot import show
from rasterio.windows import Window
from pyproj import CRS, Transformer
import os
import math
import numpy as np
from tqdm import tqdm_notebook as tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg") # so figures can be save in background
import uuid
import sys

IMAGERY = '/home/matus/Documents/Whales/Imagery/non-whale/Pansharpened_Imagery/pansharpened_22APR13153029-M2AS_R1C1-050061041020_01_P001.TIF'
WINDOW_SIZE = 112
STRIDE = 0.75

def saveTile(tile, coordinates): # Could be consolidated with window generator

	#window_save = np.moveaxis(tile, 0, -1) # reorder to channel-last
	outfile = "tiles/" + str(coordinates) + str(uuid.uuid4())[:4] + ".png"
	matplotlib.image.imsave(outfile, tile)

def progress(progress, total): # Creates animated progress bar

	done = progress+1

	# Bar construction:
	bar_length = 50
	bar_done = math.floor((float(done) / float(total)) * float(bar_length))
	bar_togo = bar_length - bar_done
	percent = "{:.0f}".format(math.floor(((float(done) / float(total))) * 100))
	percent_exact = float(done) / float(total)

	# Print bar:
	print(" " + str(percent) + "% "
		+ "[" + "="*int(bar_done) + "-"*int(bar_togo) + "]")

	# Erases existing line so bar appears animated:
	sys.stdout.write('\x1b[1A')
	sys.stdout.write('\x1b[2K')

def generateTile(dataset, coll_off, row_off): # Generates tile from sat imagery

	'''
	https://rasterio.readthedocs.io/en/latest/topics/windowed-rw.html#windowrw
	'''

	# Generate window:
	window = dataset.read((3,2,1), window=Window(coll_off,row_off,WINDOW_SIZE,WINDOW_SIZE)) #### OR 5,3,2 for full-band imagery or 3,2,1 for HD
	
	# Generate window for each band:
	window_red = dataset.read((3), window=Window(coll_off,row_off,WINDOW_SIZE,WINDOW_SIZE)) #### OR 5,3,2 for full-band imagery or 3,2,1 for HD
	window_grn = dataset.read((2), window=Window(coll_off,row_off,WINDOW_SIZE,WINDOW_SIZE))
	window_blu = dataset.read((1), window=Window(coll_off,row_off,WINDOW_SIZE,WINDOW_SIZE))

	# Check for no data pixels, indicating edge of imagery:
	nodata_check = False
	if 0 in window_red:
		nodata_check = True

	# Perform min-max stretch:
	def stretch(band, min, max):
		output = ((band - min)/(max - min)) * 255

		# Constraining outputs to no higher than 255:
		output[output > 255] = 255

		return output

	# Min-Max normalizations from https://automating-gis-processes.github.io/CSC/notebooks/L5/plotting-raster.html
	# For CCB:
	r_min, r_max = 53, 237
	g_min, g_max = 96, 223
	b_min, b_max = 111, 239

	window_red = stretch(window_red, r_min, r_max).astype(np.uint8)
	window_grn = stretch(window_grn, g_min, g_max).astype(np.uint8)
	window_blu = stretch(window_blu, b_min, b_max).astype(np.uint8)

	window = np.dstack((window_red, window_grn, window_blu)) # re-assembles bands

	# Find window index of brightest pixel in red band:
	brightest_index = np.unravel_index(window_red.argmax(), window_red.shape)

	# Generate coordinates of window centre in WGS84:
	coordinates = rasterio.transform.xy(dataset.transform, row_off+brightest_index[0], coll_off+brightest_index[1])
	transformer = Transformer.from_crs(int(str(dataset.crs)[5:]), 4326) # dataset.crs gets the EPSG code of current dataset
	coordinates = transformer.transform(coordinates[0], coordinates[1])

	return window, coordinates, nodata_check # also return coordinates of window centre for logging.

dataset = rasterio.open(IMAGERY)

if not os.path.exists('tiles'):
	os.makedirs('tiles')

# Dataset metadata:
print()
print("Opening dataset:", dataset.name)
print("Number of bands:", dataset.count)
print("Dataset dimensions:", dataset.width, dataset.height)
print("Dataset projection:", dataset.crs)
print()

number_of_tiles = math.ceil(dataset.width / (WINDOW_SIZE * STRIDE)) * math.ceil(dataset.height / (WINDOW_SIZE * STRIDE))
print("Window size:", str(WINDOW_SIZE))
print("Stride:", str(STRIDE))
print("Number of tiles:", str(number_of_tiles))
current_tile = 0

# Tiling loop:

for y,x in np.ndindex((dataset.height, dataset.width)):
	if x % (WINDOW_SIZE*STRIDE) == 0 and y % (WINDOW_SIZE*STRIDE) == 0:


		# Progress bar:
		current_tile +=1
		progress(current_tile, number_of_tiles)
		# Get tile:
		tile, coordinates, nodata_check = generateTile(dataset, x, y)
		#tile = np.moveaxis(tile, 0, -1)

		# If tile is the correct size, save. If not (i.e. edge piece), don't save:
		if tile.shape == (WINDOW_SIZE, WINDOW_SIZE, 3) and nodata_check == False:
			saveTile(tile, coordinates)