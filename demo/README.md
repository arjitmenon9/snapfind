Static web demo of SnapFind's search, deployed on Vercel (https://snapfind-gravityjs.vercel.app).

It searches the full 488-image SnapFind test set (493 pages). The pages were read ahead of time with PaddleOCR PP-OCRv5; search, typo matching, plain-English filters and in-image highlighting run in the browser. Page images are in img/, text, word positions, labels and entities in demo_data.json.
