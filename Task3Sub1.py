import numpy as np 
import cv2
import matplotlib.pyplot as plt

def convolve(image,kernel,padding=1):
    image_height , image_width = image.shape
    kernel_height , kernel_width = kernel.shape
    padding = kernel_height // 2
    ### Check Size Of Kernel ###
    if  kernel_height % 2 == 0 and kernel_width % 2 == 0 :   # type: ignore
        print("Kernel Is InValid")
        raise TypeError
    
    padded_image = np.zeros((image_height+2*padding,image_width+2*padding))
    padded_image[padding: padding + image_height ,padding:padding + image_width] = image.copy()

    new_image = np.zeros((image.shape))

    flip_image = np.fliplr((np.flipud(kernel)))

    for i in range(image_height):
        for j in range(image_width):
            region = padded_image[i:i+kernel_height,j:j+kernel_width]
            result = np.sum((region*flip_image))
            new_image[i,j] = result
    new_image = np.clip(new_image,0,255)
    return new_image.astype(np.uint8)

### Test Code ###
img = cv2.imread('image.jpg',cv2.IMREAD_GRAYSCALE)
fig ,axes = plt.subplots(2,3,figsize=(15,10))

### Original Image ###
axes[0,0].imshow(img,cmap='gray')
axes[0,0].set_title('Original Image')
axes[0,0].axis('off')

### Box Filter ###
axes[0,1].imshow(convolve(img,np.ones((5,5))/25),cmap='gray')
axes[0,1].set_title('Box Filter')
axes[0,1].axis('off')

### Horizontal Sobel Filter ###
axes[0,2].imshow(convolve(img,np.array([[-1,0,1],[-2,0,2],[-1,0,1]])),cmap='gray')
axes[0,2].set_title('Horizontal Sobel Filter')
axes[0,2].axis('off')

### Vetical Sobel Filter ###
axes[1,0].imshow(convolve(img,np.array([[-1,-2,-1],[0,0,0],[1,2,1]])),cmap='gray')
axes[1,0].set_title('Vetical Sobel Filter')
axes[1,0].axis('off')

### Guassian Filter ###
Guassian_Filter = cv2.GaussianBlur(img,(13,13),100)  # type: ignore # We Can Change The Size Of Kernel And Sigma
axes[1,1].imshow(Guassian_Filter,cmap='gray')
axes[1,1].set_title('Guassian Filter')
axes[1,1].axis('off')

### Median Filter ### 
Median_Filter = cv2.medianBlur(img,13)  # type: ignore
axes[1,2].imshow(Median_Filter,cmap='gray')
axes[1,2].set_title('Median Filter')
axes[1,2].axis('off')

### Show ###
plt.show()
         








    






