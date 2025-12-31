#Only add your code inside the function (including newly improted packages)
# You can design a new function and call the new function in the given functions. 
# Not following the project guidelines will result in a 10% reduction in grades

import cv2
import numpy as np
import matplotlib.pyplot as plt

 
def manual_match(des1, des2):
    matches = []
    for i, d1 in enumerate(des1):
        dists = [np.linalg.norm(d1 - d2) for d2 in des2]
        idx = np.argsort(dists)
        if dists[idx[0]] < 0.8 * dists[idx[1]]:
            matches.append(cv2.DMatch(i, idx[0], dists[idx[0]]))
    return matches


def compute_homography(kp1, kp2, matches):
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    H, _ = cv2.findHomography(pts2, pts1, cv2.RANSAC)
    return H

def warp_and_blend(img1, img2, H):
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    corners2 = np.float32([[0,0], [0,h2], [w2,h2], [w2,0]]).reshape(-1,1,2)
    corners2_trans = cv2.perspectiveTransform(corners2, H)
    corners1 = np.float32([[0,0], [0,h1], [w1,h1], [w1,0]]).reshape(-1,1,2)
    all_corners = np.concatenate((corners1, corners2_trans), axis=0)

    [xmin, ymin] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [xmax, ymax] = np.int32(all_corners.max(axis=0).ravel() + 0.5)
    tx, ty = -xmin, -ymin
    H_translate = np.array([[1, 0, tx],
                            [0, 1, ty],
                            [0, 0, 1]])

    warped2 = cv2.warpPerspective(img2, H_translate @ H, (xmax - xmin, ymax - ymin))
    canvas = np.zeros((ymax - ymin, xmax - xmin, 3), dtype=np.uint8)
    canvas[ty:ty+h1, tx:tx+w1] = img1

    # Masks
    mask1 = (canvas > 0).all(axis=2)
    mask2 = (warped2 > 0).all(axis=2)
    overlap = mask1 & mask2

    # Pixel difference
    diff = np.mean(np.abs(canvas.astype(np.int16) - warped2.astype(np.int16)), axis=2)

    result = canvas.copy()

    for c in range(3):
        #  take from warped2 where difference is small 
        result[:,:,c][overlap & (diff < 20)] = warped2[:,:,c][overlap & (diff < 20)]

        # also take from warped2 where canvas pixel is much darker (foreground silhouette)
        result[:,:,c][overlap & (canvas[:,:,c] < 50) & (diff > 30)] = warped2[:,:,c][overlap & (canvas[:,:,c] < 50) & (diff > 30)]

        # fill warped2-only areas
        result[:,:,c][(mask2 & ~mask1)] = warped2[:,:,c][(mask2 & ~mask1)]

    return result


def stitch_background(img1, img2, savepath=''):
    "The output image should be saved in the savepath."
    "Do NOT modify the code provided."
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    sift = cv2.xfeatures2d.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    matches = manual_match(des1, des2)
    H = compute_homography(kp1, kp2, matches)
    result = warp_and_blend(img1, img2, H)

    cv2.imwrite(savepath, result)
    return

if __name__ == "__main__":
    img1 = cv2.imread('./images/t1_1.png')
    img2 = cv2.imread('./images/t1_2.png')
    savepath = 'task1.png'
    stitch_background(img1, img2, savepath=savepath)