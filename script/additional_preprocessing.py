import cv2
# import SimpleITK as sitk
import os
import numpy as np
import pandas as pd

#General Configuration
dataset_raw_path =  ""
result_path = ""

# Functions
def preprocess_image(image):
    image = cv2.normalize(image, None, alpha=-28, beta=225,norm_type=cv2.NORM_MINMAX)
    image = cv2.convertScaleAbs(image, alpha=1.3, beta=1)
    image = cv2.normalize(image, None, alpha=-28, beta=255,norm_type=cv2.NORM_MINMAX)
    # image = cv2.resize(image, (228,228), interpolation=cv2.INTER_CUBIC)

    return image


def show(image):
    cv2.imshow("",image)
    cv2.waitKey(0)


def test_preprocess_image():
    sample_path =  "sample-image"
    images = [] 
    for file in os.listdir(sample_path):
        im_path = os.path.join(sample_path,file)
        print(f"read {im_path}")
        images.append(cv2.imread(im_path))
    im_prep =  [preprocess_image(image) for image in images]
    
    concatenated = []
    for i in range (len (images)):
        if len(concatenated) == 0:
            concatenated = np.concatenate((images[i], im_prep[i]), axis=1)
        else:
            concatenated = np.append(concatenated,np.concatenate((images[i], im_prep[i]), axis=1), axis=0)
    show(concatenated)


#Running script & main
# test_preprocess_image()

def preprocess_path(path, name, target_dir):
    print(f"Saving {target_dir}/{name}")
    #load image
    image = cv2.imread(os.path.join(path, name))
    image = preprocess_image(image)
    # print(image)
    # if not os.path.isdir(path):
    os.makedirs(target_dir, exist_ok=True)
    status = cv2.imwrite(os.path.join(target_dir, name),image)
    # print(os.path.join(target_dir, name))
    # print(status)
    
#recursive
def process(path,target_path):
    for f in os.listdir(path):
        if os.path.isfile(os.path.join(path,f)):
            preprocess_path(path,f,target_path)
        else:
            process(os.path.join(path, f), os.path.join(target_path, f))

target_path =  "../dataset_new"
dataset_path = "../dataset_final"

process(dataset_path, target_path )
                







