# Basic imports:
import cv2
import math
import os
import shutil
import sys
import uuid
import random

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg") # so figures can be save in background


from tensorflow.keras.models import load_model

def progress(done, total): # Creates animated progress bar

	# Bar construction:
	bar_length = 50
	bar_done = math.floor((float(done) / float(total)) * float(bar_length))
	bar_togo = bar_length - bar_done

	percent_exact = float(done) / float(total)

	# Printn percent_exact as a percentage with two decimal points:
	percent = "{:.2f}".format(percent_exact * 100)
	print(" " + str(percent) + "% "
		+ "[" + "="*int(bar_done) + "-"*int(bar_togo) + "]")

	# Erases existing line so bar appears animated:
	sys.stdout.write('\x1b[1A')
	sys.stdout.write('\x1b[2K')

def classifyTile(infile): # Classifies tile as whale or nonwhale

	# load the input image
	image = cv2.imread(infile)

	# our model was trained on RGB ordered images but OpenCV represents
	# images in BGR order, so swap the channels, and then resize to
	# 224x224 (the input dimensions for VGG16)
	image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
	image = cv2.resize(image, (224, 224))

	# convert the image to a floating point data type and perform mean
	# subtraction
	image = image.astype("float32")
	mean = np.array([123.68, 116.779, 103.939][::-1], dtype="float32")
	image -= mean

	# pass the image through the network to obtain our predictions
	predictions = model.predict(np.expand_dims(image, axis=0), verbose=0)[0]
	
	# Create dictionary of results:
	result = {classes[i]: predictions[i] for i in range(len(classes))}

	del image, predictions

	return result

# Classification parameters:
MODEL_PATH = '/home/matus/Documents/Whales/new_model/testing/saved_model_colour_norm1.keras'
infolder = '/home/matus/Documents/Whales/new_model/Paper_3_Processing/tiles_1'
classification_results_outfile = 'classification_results_CN15.csv'

classes = ["nonwhale", "whale"]

# Load model and gather input data:
model = load_model(MODEL_PATH)
images = os.listdir(infolder)

# Create an empty output data frame if a saved one doesn't exist:
if not os.path.exists(classification_results_outfile):
    classification_results_empty = pd.DataFrame({'image': images, 'model_output': ['empty'] * len(images)})
    classification_results_empty.to_csv(classification_results_outfile, index=False)

# Import the latest saved classification results, or the empty one we just made:
classification_results = pd.read_csv(classification_results_outfile)

# Check how many tiles are already classified and how many are left to classify:
count_to_go = len(classification_results[classification_results['model_output'] == 'empty'])
count_done = len(classification_results) - count_to_go

print(f"Tiles to classify: {count_to_go}")
print(f"Tiles already classified: {count_done}")

# Main Processing Loop: run through tiles and classify them:
for index, row in classification_results.iterrows():
    
    # Only process tiles with no stored results:
    if row['model_output'] == 'empty':

        infile = os.path.join(infolder, row['image'])
        
        # Classify the tile:
        result = classifyTile(infile)
        
        # Store the result in the DataFrame:
        classification_results.at[index, 'model_output'] = result

    if index % 1000 == 0: # Save current state every 1000 tiles:
        # Save the current state of the DataFrame out to the  previously-made CSV file:
        classification_results.to_csv(classification_results_outfile, index=False)
    
    # Tick up counters, print progress:
    count_done += 1
    count_to_go -= 1
    progress(count_done, len(classification_results))
    
# Save the final results to the CSV file:
classification_results.to_csv(classification_results_outfile, index=False)