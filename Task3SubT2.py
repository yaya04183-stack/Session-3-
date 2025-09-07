import numpy as np 
import cv2
import matplotlib.pyplot as plt

img = cv2.imread('shapes.jpg')
out = img.copy()

blue_lower = np.array([240,0,0])
blue_upper = np.array([255,10,10])
blue_mask = np.logical_and(np.all(img>=blue_lower,axis=-1),np.all(img<=blue_upper,axis=-1))

red_lower = np.array([0,0,230])
red_upper = np.array([10,10,255])
red_mask = np.logical_and(np.all(img>=red_lower,axis=-1),np.all(img<=red_upper,axis=-1))

black_lower = np.array([0,0,0])
black_upper = np.array([10,10,10])
black_mask = np.logical_and(np.all(img>=black_lower,axis=-1),np.all(img<=black_upper,axis=-1))

out[blue_mask] = (0,0,0)
out[red_mask] = (255,0,0)
out[black_mask] = (0,0,255)

img = img[:,:,::-1] 
out = out[:,:,::-1]
### Test Code ### 
fig ,axes = plt.subplots(1,2)

axes[0].imshow(img)
axes[0].set_title('Original Image')
axes[0].axis('off')

axes[1].imshow(out)
axes[1].set_title('Processed Image')
axes[1].axis('off')

plt.show()
