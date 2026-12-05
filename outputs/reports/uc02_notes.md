# UC-02 Notes: Upload Driver Image

Owner: Aaron Amano
Last Updated: December 4, 2026

## Current Status

The user can toggle/select the options: Face or Cabin. The user can also upload an image of 3 different formats: jpg, jpeg, or png. Afterwards, the user can click on the "Analyze Image" button

## How it works

After the user uploads an image, its file path is obtained and passed to the classify_driver() function.

## Limitations
- the user would need to determine if the image they're uploading is a face or cabin image
- the user can only upload one image at a time
