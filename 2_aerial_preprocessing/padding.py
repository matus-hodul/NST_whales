import cv2
import os
import pandas as pd
import numpy as np


#################
## USER INPUT  ##
#################

input_photos = '/home/matus/Documents/Whales/new_model/Paper_3_Processing/Training_Data_Generator/Source/AnnotatedPhotos'
outfolder = '/home/matus/Documents/Whales/new_model/Paper_3_Processing/Training_Data_Generator/Downsample/padded'

# Whether using simulated imagery with /10 smaller size:
SIMULATED = False

# Modelling parameters:
target_tilesize = 112
target_resolution = 0.30 # m

##################
## INITIALIZING ##
##################

# Import annotation file:
annotation_file = 'Whale_Annotations.csv'
annotations = pd.read_csv(annotation_file)

# Initialize failed padding list:
failed = []


###############
## MODEL RUN ##
###############

# Loop through photos in selected input folder:
photo_list = os.listdir(input_photos)
for photo_name in photo_list:

	# Get base name of photo for referencing annotation database by,
	# if present, stripping style reference name from photo name
	# This is a bit hacky, may need updating
	if "--" in photo_name:
		annotation_name = photo_name.split('--')[-1]
	else:
		annotation_name = photo_name

	###################
	## PREPROCESSING ##
	###################

	print("-- {} --".format(photo_name))

	# Set up photos and infile paths:
	infile = os.path.join(input_photos, photo_name)
	photo = cv2.imread(infile)

	# Extract scale of image from annotation database:
	try:
		photo_resolution = annotations.loc[annotations['PHOTO'] == annotation_name, 'RESOLUTION'].item()
	except:
		print(photo_name + " has no annotation")

	if SIMULATED == True:
		photo_resolution = photo_resolution *10

	scale_factor = (photo_resolution / target_resolution)


	##############################
	## CALCULATE NEEDED PADDING ##
	##############################

	# Calculate height and width of photo in metres:
	photo_h_m = photo.shape[0] * photo_resolution
	photo_w_m = photo.shape[1] * photo_resolution

	# Calculate the necessary padding, first in metres, then in pixels:
	delta_h_m = (target_tilesize * target_resolution) - photo_h_m
	delta_w_m = (target_tilesize * target_resolution) - photo_w_m

	delta_h_pxl = int(delta_h_m / photo_resolution)
	delta_w_pxl = int(delta_w_m / photo_resolution)
	print("Padding needed (w, h):", delta_w_pxl, delta_h_pxl)


	##########################
	## FIND EXTENT OF WHALE ##
	##########################

	# Find x and y limits for where whale starts:
	x1 = int(annotations.loc[annotations['PHOTO'] == annotation_name, 'x1'].item())
	x2 = int(annotations.loc[annotations['PHOTO'] == annotation_name, 'x2'].item())
	x3 = int(annotations.loc[annotations['PHOTO'] == annotation_name, 'x3'].item())
	x4 = int(annotations.loc[annotations['PHOTO'] == annotation_name, 'x4'].item())
	y1 = int(annotations.loc[annotations['PHOTO'] == annotation_name, 'y1'].item())
	y2 = int(annotations.loc[annotations['PHOTO'] == annotation_name, 'y2'].item())
	y3 = int(annotations.loc[annotations['PHOTO'] == annotation_name, 'y3'].item())
	y4 = int(annotations.loc[annotations['PHOTO'] == annotation_name, 'y4'].item())

	x,y = [x1, x2, x3, x4],[y1, y2, y3, y4]

	if SIMULATED == True:
		x = [int(i/10) for i in x]
		y = [int(i/10) for i in y]

	x.sort(), y.sort()

	# Maximum possible pads before running into whale:
	# if coords are out of frame of the photo, it will result in negative pads,
	# which will crash the system. So max(0, value) returns 0 if value is negative
	pad_top = max(0, y[0])
	pad_bottom = max(0, photo.shape[0] - y[3])
	pad_left = max(0, x[0])
	pad_right = max(0, photo.shape[1] - x[3])

	print("Max pads available: t {}, b {}, l {}, r {}".format(pad_top, pad_bottom, pad_left, pad_right))


	#############################
	## CROP IMAGE IF TOO LARGE ##
	#############################
	
	crop_key = [0,0,0,0] # [top, bottom, left, right] pixels

	if delta_h_pxl < 0:

		crop_h = abs(delta_h_pxl)

		if pad_top > pad_bottom:
			crop_key[0] = crop_h
		else:
			crop_key[1] = crop_h

		delta_h_pxl = 0


	if delta_w_pxl < 0:
		crop_w = abs(delta_w_pxl)

		if pad_left > pad_right:
			crop_key[2] = crop_w
		else:
			crop_key[3] = crop_w

		delta_w_pxl = 0

	# Execute crop (via index slicing):
	print("Cropping needed: {}".format(crop_key))
	photo = photo[crop_key[0]:photo.shape[0]-crop_key[1], crop_key[2]:photo.shape[1]-crop_key[3]]

	try:
		##########################
		## CREATING PADDING KEY ##
		##########################

		pad_h_total = pad_top + pad_bottom
		pad_w_total = pad_left + pad_right

		# print("\nNeeded padding:")
		# print(delta_h_pxl, delta_w_pxl)
		# print("\nAvailable in maxpads:")
		# print(pad_h_total, pad_w_total)

		# Number of pads:
		pad_h_count, pad_h_remainder = divmod(delta_h_pxl, pad_h_total)
		pad_w_count, pad_w_remainder = divmod(delta_w_pxl, pad_w_total)

		# print("\nPading count and remainder:")
		# print(pad_h_count, pad_w_count)
		# print(pad_h_remainder, pad_w_remainder)

		# Create pad run keys:
		key_length = max(pad_h_count, pad_w_count) + 1
		pad_key = np.zeros((4,key_length), dtype='int')

		# Populate height pads into key:
		for p in range(pad_h_count):
			pad_key[0,p] = pad_top
			pad_key[1,p] = pad_bottom

		if pad_h_remainder <= pad_top: #divide up the remainder between top and bottom:
			pad_key[0,pad_h_count] = pad_h_remainder
		else:
			pad_key[0,pad_h_count] = pad_top
			pad_key[1,pad_h_count] = pad_h_remainder - pad_top

		# Populate width pads into key:
		for p in range(pad_w_count):
			pad_key[2,p] = pad_left
			pad_key[3,p] = pad_right

		if pad_w_remainder <= pad_left: #divide up the remainder between top and bottom:
			pad_key[2,pad_w_count] = pad_w_remainder
		else:
			pad_key[2,pad_h_count] = pad_left
			pad_key[3,pad_h_count] = pad_w_remainder - pad_left


		#########################
		## EXECUTE THE PADDING ##
		#########################

		pad_key = np.transpose(pad_key) # flip array for better looping

		pad_key_print = pd.DataFrame(pad_key, columns=['top', 'bottom', 'left', 'right'])
		print(pad_key_print)

		for pad in pad_key:
			photo = cv2.copyMakeBorder(photo, pad[0], pad[1], pad[2], pad[3],
				cv2.BORDER_REFLECT_101)
		'''
		Note:
		cv2.BORDER_REFLECT vs cv2.BORDER_REFLECT_101:

		reflect_101 does not duplicate the outermost row of pixels (dcb|abcd|dcb)
		while reflect does (dcba|abcd|dcba). Notice the inclusion of pixel 'a'
		in the reflect example, and not in the reflect_101 example. 

		I don't think there's a functional difference for us, so I have
		arbitrarily chosen to use reflect_101 here.

		'''
		
		print()
		outfile = os.path.join(outfolder, "pad_" + photo_name)
		cv2.imwrite(outfile, photo)

	except:
		print("Photo {} failed, adding to failed list".format(photo_name))
		fail_append = [photo_name, delta_h_pxl, delta_w_pxl]
		failed.append(fail_append)

# Print list of failed photos:
print("\nFailed Photos")
failed_photos = pd.DataFrame(failed, columns = ['photo', 'delta_h', 'delta_w'])
print(failed_photos)