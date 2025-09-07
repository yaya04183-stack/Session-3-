import numpy as np
import PIL 
import matplotlib.pyplot as plt 
import cv2
def convolution (image,kernel,padding=1):
    image_height , image_width = image.shape
    kernel_height , kernel_width = kernel.shape

    padded_image_height = image_height + 2*padding
    padded_image_width = image_width + 2*padding

    padded_image = np.zeros((padded_image_height,padded_image_width))
    padded_image[padding:padding + image_height , padding:padding + image_width] = image.copy()

    new_image = np.zeros(image.shape)
    flip_kernel = np.fliplr(np.flipud(kernel))

    for i in range (image_height):
        for j in range (image_width):
            region = padded_image[i:i + kernel_height,j:j+kernel_width]
            result = np.sum(region*flip_kernel)
            new_image[i,j] = result

    new_image = np.clip(new_image,0,255)
    return new_image.astype(np.uint8)


horizontal_sobel_image = np.array([[-1,0,1],[-2,0,2],[-1,0,1]])
vertical_sobel_image = np.array([[1,2,1],[0,0,0],[-1,-2,-1]])

path = 'image.jpg'
img = cv2.imread(path,cv2.IMREAD_GRAYSCALE)
fig,axes = plt.subplots(2, 2, figsize=(8,8))
axes[0,0].imshow(img,cmap='grey')
axes[0,0].set_title("Orginal Image")
axes[0,0].axis('off')

axes[1,0].imshow(horizontal_sobel_image,cmap='gray')
axes[1,0].set_title('Horizontal Sobel Filter')
axes[1,0].axis('off')

axes[1,1].imshow(vertical_sobel_image,cmap='gray')
axes[1,1].set_title('vertical Sobel Filter')
axes[1,1].axis('off')

axes[0,1].axis('off')

plt.tight_layout()
plt.show()














    






