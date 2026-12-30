import os
import cv2 as cv
import numpy as np

IMAGE_PATH = "dog.jpg"

# All output images go into one folder .
OUTPUT_DIR = "output_images"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save(name, picture):
   
    path = os.path.join(OUTPUT_DIR, name)
    cv.imwrite(path, picture)
    print("Saved:", path)


# Load the colour image and check it really loaded.
img = cv.imread(IMAGE_PATH)
if img is None:
    print("Error: could not load", IMAGE_PATH)
    print("Check the file name and make sure the image is in this folder.")
    raise SystemExit(1)

img2 = cv.imread(IMAGE_PATH, 0)
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

print("Colour image shape:", img.shape)
print("Greyscale image shape:", img2.shape)
save("q1_greyscale.jpg", img2)


print("Colour pixel [100, 150]:", img[100, 150])
print("Greyscale pixel [100, 150]:", img2[100, 150])

wrong_img = cv.imread("image.jpg")
if wrong_img is None:
    print("Error: Image not found")
else:
    print("Image loaded successfully")


small = cv.resize(img, (100, 100), interpolation=cv.INTER_AREA)
medium = cv.resize(img, (300, 300), interpolation=cv.INTER_AREA)
large = cv.resize(img, (600, 600), interpolation=cv.INTER_CUBIC)

save("q4_resize_100x100.jpg", small)
save("q4_resize_300x300.jpg", medium)
save("q4_resize_600x600.jpg", large)


wide = cv.resize(img, (500, 100), interpolation=cv.INTER_AREA)
save("q5_resize_500x100_distorted.jpg", wide)


for k in [3, 9, 21]:
    blurred = cv.GaussianBlur(img, (k, k), 0)
    save(f"q6_blur_{k}x{k}.jpg", blurred)


thresholds = [(50, 100), (100, 200), (200, 300)]
for low, high in thresholds:
    edges = cv.Canny(gray, low, high)
    save(f"q7_canny_{low}_{high}.jpg", edges)


blurred_gray = cv.GaussianBlur(gray, (5, 5), 0)

edges_original = cv.Canny(gray, 100, 200)
edges_blurred = cv.Canny(blurred_gray, 100, 200)

save("q8_canny_original.jpg", edges_original)
save("q8_canny_after_blur.jpg", edges_blurred)


black_img = np.zeros((200, 200), dtype=np.uint8)
white_img = np.full((200, 200), 255, dtype=np.uint8)

save("q9_black_200x200.jpg", black_img)
save("q9_white_200x200.jpg", white_img)


diagonal = np.eye(200, dtype=np.uint8) * 255
save("q10_diagonal.jpg", diagonal)

diagonal_edges = cv.Canny(diagonal, 50, 150)
save("q10_diagonal_canny.jpg", diagonal_edges)

print("All done. Check the", OUTPUT_DIR, "folder.")
