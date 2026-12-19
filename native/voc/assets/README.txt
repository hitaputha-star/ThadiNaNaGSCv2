OPTIONAL detector models. Put the files in this folder (native/voc/assets/); the build copies them into the app.

A) yolo11n.tflite   (YOLO11n on TensorFlow Lite, CPU)
   !pip -q install ultralytics
   !yolo export model=yolo11n.pt format=tflite imgsz=640
   Download yolo11n_saved_model/yolo11n_float32.tflite (or _float16.tflite) and rename it  yolo11n.tflite

B) yolo11n416.param + yolo11n416.bin   (YOLO11n on NCNN, 416x416, Vulkan GPU - faster)
   !pip -q install ultralytics
   !yolo export model=yolo11n.pt format=ncnn imgsz=416
   Inside the folder  yolo11n_ncnn_model/  rename
        model.ncnn.param  ->  yolo11n416.param
        model.ncnn.bin    ->  yolo11n416.bin
   and put both here. (Choose "YOLO11n NCNN 416 (GPU)" in the Follow panel -> DETECT tab.)

If a model is missing the app keeps working with the other detectors (EfficientDet is always built in).
(YOLO11 is AGPL-3.0 licensed - fine for personal use.)
