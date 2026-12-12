import warnings
warnings.filterwarnings('ignore')

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import vgg19

import time, datetime

infolder = '/home/matus/Documents/Whales/new_model/Paper_3_Processing/Training_Data_Generator/Source/AnnotatedPhotos'
outfolder = '/home/matus/Documents/Whales/new_model/Paper_3_Processing/Training_Data_Generator/NST/NST_nonpad'
style_image_path = '/home/matus/Documents/Whales/new_model/Paper_3_Processing/Training_Data_Generator/Source/Style/31A.jpg'
style_image = '31A_30CM' # just for output naming

# Check for and assign GPU:
physical_device = tf.config.experimental.list_physical_devices('GPU')
print(f'Device found : {physical_device}')

# Basic Utilities:
def timeElapsed(start_time):
	# Prints time elapsed since desired point in code
	# Must be paired with start_time = time.time() wherever you want to start timing from
	
	timeElapsed = time.time() - start_time
	m, s = divmod(timeElapsed, 60)
	h, m = divmod(m, 60)
	return "(%d:%02d:%02d)" % (h, m, s)

def progress(progress, total):
	# Creates animated progress bar
	# May not work on non-linux systems, not critical to the actual modelling
	
	import math, sys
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

# NST model:
def nst(base_image_path, style_reference_image_path, outfile, iterations=3000):
	# Based on:
	# Neural style transfer by F. Chollet
	# https://keras.io/examples/generative/neural_style_transfer/

	# Weights of the different loss components
	# Manually tuned for right whale simulation
	total_variation_weight = 1e-5
	style_weight = 1e-6
	content_weight = 2.5e-7

	# Dimensions of the generated picture.
	width, height = keras.preprocessing.image.load_img(base_image_path).size

	# Keep the relative size of imput for the output image, to make it easy to
	# downsample to satellite res, but need to divide it by 10 for memory purposes
	img_nrows = int(height/10)
	img_ncols = int(width/10)

	# Image preprocessing / deprocessing utilities
	def preprocess_image(image_path):
		# Util function to open, resize and format pictures into appropriate tensors
		img = keras.preprocessing.image.load_img(
			image_path, target_size=(img_nrows, img_ncols)
		)
		img = keras.preprocessing.image.img_to_array(img)
		img = np.expand_dims(img, axis=0)
		img = vgg19.preprocess_input(img)
		return tf.convert_to_tensor(img)

	def deprocess_image(x):
		# Util function to convert a tensor into a valid image
		x = x.reshape((img_nrows, img_ncols, 3))
		# Remove zero-center by mean pixel
		x[:, :, 0] += 103.939
		x[:, :, 1] += 116.779
		x[:, :, 2] += 123.68
		# 'BGR'->'RGB'
		x = x[:, :, ::-1]
		x = np.clip(x, 0, 255).astype("uint8")
		return x
	
	def gram_matrix(x):
		# The gram matrix of an image tensor (feature-wise outer product)
		x = tf.transpose(x, (2, 0, 1))
		features = tf.reshape(x, (tf.shape(x)[0], -1))
		gram = tf.matmul(features, tf.transpose(features))
		return gram

	# The "style loss" is designed to maintain
	# the style of the reference image in the generated image.
	# It is based on the gram matrices (which capture style) of
	# feature maps from the style reference image
	# and from the generated image

	def style_loss(style, combination):
		S = gram_matrix(style)
		C = gram_matrix(combination)
		channels = 3
		size = img_nrows * img_ncols
		return tf.reduce_sum(tf.square(S - C)) / (4.0 * (channels**2) * (size**2))

	# An auxiliary loss function
	# designed to maintain the "content" of the
	# base image in the generated image

	def content_loss(base, combination):
		return tf.reduce_sum(tf.square(combination - base))


	# The 3rd loss function, total variation loss,
	# designed to keep the generated image locally coherent

	def total_variation_loss(x):
		a = tf.square(
			x[:, : img_nrows - 1, : img_ncols - 1, :] - x[:, 1:, : img_ncols - 1, :]
		)
		b = tf.square(
			x[:, : img_nrows - 1, : img_ncols - 1, :] - x[:, : img_nrows - 1, 1:, :]
		)
		return tf.reduce_sum(tf.pow(a + b, 1.25))


	# Build a VGG19 model loaded with pre-trained ImageNet weights
	model = vgg19.VGG19(weights="imagenet", include_top=False)

	# Get the symbolic outputs of each "key" layer (we gave them unique names).
	outputs_dict = dict([(layer.name, layer.output) for layer in model.layers])

	# Set up a model that returns the activation values for every layer in
	# VGG19 (as a dict).
	feature_extractor = keras.Model(inputs=model.inputs, outputs=outputs_dict)

	# List of layers to use for the style loss.
	style_layer_names = [
		"block1_conv1",
		"block2_conv1",
		"block3_conv1",
		"block4_conv1",
		"block5_conv1",
	]
	# The layer to use for the content loss.
	content_layer_name = "block5_conv2"

	def compute_loss(combination_image, base_image, style_reference_image):
		input_tensor = tf.concat(
			[base_image, style_reference_image, combination_image], axis=0
		)
		features = feature_extractor(input_tensor)

		# Initialize the loss
		loss = tf.zeros(shape=())

		# Add content loss
		layer_features = features[content_layer_name]
		base_image_features = layer_features[0, :, :, :]
		combination_features = layer_features[2, :, :, :]
		loss = loss + content_weight * content_loss(
			base_image_features, combination_features
		)
		# Add style loss
		for layer_name in style_layer_names:
			layer_features = features[layer_name]
			style_reference_features = layer_features[1, :, :, :]
			combination_features = layer_features[2, :, :, :]
			sl = style_loss(style_reference_features, combination_features)
			loss += (style_weight / len(style_layer_names)) * sl

		# Add total variation loss
		loss += total_variation_weight * total_variation_loss(combination_image)
		return loss

	@tf.function
	def compute_loss_and_grads(combination_image, base_image, style_reference_image):
		with tf.GradientTape() as tape:
			loss = compute_loss(combination_image, base_image, style_reference_image)
		grads = tape.gradient(loss, combination_image)
		return loss, grads

	# Training the loop
	optimizer = keras.optimizers.SGD(
		keras.optimizers.schedules.ExponentialDecay(
			initial_learning_rate=100.0, decay_steps=100, decay_rate=0.96
		)
	)

	base_image = preprocess_image(base_image_path)
	style_reference_image = preprocess_image(style_reference_image_path)
	combination_image = tf.Variable(preprocess_image(base_image_path))

	for i in range(1, iterations + 1):
		progress(i, iterations)
		loss, grads = compute_loss_and_grads(combination_image, base_image, style_reference_image)
		optimizer.apply_gradients([(grads, combination_image)])
		if i == iterations:
			#print("Iteration %d: loss=%.2f" % (i, loss))
			img = deprocess_image(combination_image.numpy())
			#fname = result_prefix + "_at_iteration_%d.png" % i
			#fname = "output/{}_nst{}.png".format(base_image_path, str(iterations))
			#fname = f"output/{outfile}" # use when including outfile name in function args
			fname = os.path.join(outfolder, outfile)
			keras.preprocessing.image.save_img(fname, img)
			
for i, photo in enumerate(os.listdir(infolder)):
    photo = os.listdir(infolder)[i]

    start_time = time.time()

    print()
    print(f"Processing photo: {photo} -- {i+1} of {len(os.listdir(infolder))}")

    infile = os.path.join(infolder, photo)
    outfile_name = style_image + "--" + photo


    if os.path.exists(os.path.join(outfolder, outfile_name)) == False:

        # Model implementation here:
        nst(infile, style_image_path, outfile_name)

    else:
        print("Output already exists, skipping...")

    print(timeElapsed(start_time))