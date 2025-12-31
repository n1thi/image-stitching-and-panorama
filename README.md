# Image Stitching and Panorama Generation

## Overview
This project implements image stitching algorithms to generate background mosaics and panoramic images using feature matching and homography estimation. The focus is on geometric reasoning and controlled pixel-level transformations rather than black-box stitching APIs.

The project consists of **two main tasks**.

---

## Task 1: Background Stitching
- Identifies overlapping regions between two images
- Estimates homography using feature correspondences and RANSAC
- Removes moving foreground objects by leveraging background consistency
- Produces a stitched background mosaic without cropping

---

## Task 2: Image Panorama
- Automatically detects overlaps among multiple images
- Computes pairwise homographies for spatial alignment
- Warps and blends images into a single panoramic output
- Supports arbitrary overlap structure (not limited to linear panoramas)
