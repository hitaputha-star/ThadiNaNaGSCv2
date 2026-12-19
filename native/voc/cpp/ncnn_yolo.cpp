// JNI wrapper: YOLO11n (Ultralytics NCNN export, 416x416) with NCNN, Vulkan GPU if available.
#include <jni.h>
#include <android/asset_manager_jni.h>
#include <android/log.h>
#include <math.h>
#include <string>
#include <vector>

#include "net.h"
#include "gpu.h"

#define LOG(...) __android_log_print(ANDROID_LOG_INFO, "VocNcnn", __VA_ARGS__)

namespace {
struct Ctx {
    ncnn::Net net;
    int size = 416;
    bool vulkan = false;
    std::string info;
};
bool g_gpuInit = false;
}

extern "C" {

JNIEXPORT jlong JNICALL
Java_local_djiunchained_voc_NcnnYolo_nCreate(JNIEnv* env, jclass, jobject assetManager, jstring jparam, jstring jbin,
                                             jint size, jboolean useVulkan) {
    AAssetManager* mgr = AAssetManager_fromJava(env, assetManager);
    if (!mgr) return 0;
    const char* param = env->GetStringUTFChars(jparam, nullptr);
    const char* bin = env->GetStringUTFChars(jbin, nullptr);
    Ctx* c = new Ctx();
    c->size = size;
    bool gpu = false;
    if (useVulkan) {
        if (!g_gpuInit) { ncnn::create_gpu_instance(); g_gpuInit = true; }
        gpu = ncnn::get_gpu_count() > 0;
    }
    c->net.opt.use_vulkan_compute = gpu;
    c->net.opt.use_fp16_packed = true;
    c->net.opt.use_fp16_storage = true;
    c->net.opt.use_fp16_arithmetic = false;       // some Mali GPUs give wrong results with fp16 arithmetic
    c->net.opt.num_threads = 4;
    int r1 = c->net.load_param(mgr, param);
    int r2 = r1 == 0 ? c->net.load_model(mgr, bin) : -1;
    env->ReleaseStringUTFChars(jparam, param);
    env->ReleaseStringUTFChars(jbin, bin);
    if (r1 != 0 || r2 != 0) {
        LOG("load failed %d %d", r1, r2);
        delete c;
        return 0;
    }
    c->vulkan = gpu;
    c->info = gpu ? "vulkan" : "cpu";
    LOG("ncnn model loaded (%s)", c->info.c_str());
    return reinterpret_cast<jlong>(c);
}

JNIEXPORT jstring JNICALL
Java_local_djiunchained_voc_NcnnYolo_nInfo(JNIEnv* env, jclass, jlong h) {
    Ctx* c = reinterpret_cast<Ctx*>(h);
    return env->NewStringUTF(c ? c->info.c_str() : "");
}

// returns [d1, d2, data...]   (data = model output, d1 = channels (4+classes), d2 = anchors)
JNIEXPORT jfloatArray JNICALL
Java_local_djiunchained_voc_NcnnYolo_nDetect(JNIEnv* env, jclass, jlong h, jintArray argb, jint w, jint hh) {
    Ctx* c = reinterpret_cast<Ctx*>(h);
    if (!c || w <= 0 || hh <= 0) return nullptr;
    const int S = c->size;
    jint* px = env->GetIntArrayElements(argb, nullptr);
    std::vector<unsigned char> rgb((size_t)w * hh * 3);
    for (int i = 0; i < w * hh; i++) {
        unsigned int p = (unsigned int)px[i];
        rgb[i * 3 + 0] = (p >> 16) & 0xFF;
        rgb[i * 3 + 1] = (p >> 8) & 0xFF;
        rgb[i * 3 + 2] = p & 0xFF;
    }
    env->ReleaseIntArrayElements(argb, px, JNI_ABORT);

    float scale = std::min(S / (float)w, S / (float)hh);
    int nw = (int)roundf(w * scale), nh = (int)roundf(hh * scale);
    ncnn::Mat in = ncnn::Mat::from_pixels_resize(rgb.data(), ncnn::Mat::PIXEL_RGB, w, hh, nw, nh);
    int padW = S - nw, padH = S - nh;
    ncnn::Mat padded;
    ncnn::copy_make_border(in, padded, padH / 2, padH - padH / 2, padW / 2, padW - padW / 2, ncnn::BORDER_CONSTANT, 114.f);
    const float norm[3] = {1 / 255.f, 1 / 255.f, 1 / 255.f};
    padded.substract_mean_normalize(nullptr, norm);

    ncnn::Extractor ex = c->net.create_extractor();
    ex.input("in0", padded);
    ncnn::Mat out;
    if (ex.extract("out0", out) != 0) return nullptr;

    int d1 = out.h, d2 = out.w;                    // Ultralytics NCNN export: (84, 3549)
    if (out.dims == 3) { d1 = out.h; d2 = out.w; }
    jfloatArray arr = env->NewFloatArray(2 + d1 * d2);
    if (!arr) return nullptr;
    float head[2] = {(float)d1, (float)d2};
    env->SetFloatArrayRegion(arr, 0, 2, head);
    for (int r = 0; r < d1; r++)
        env->SetFloatArrayRegion(arr, 2 + r * d2, d2, out.row(r));
    return arr;
}

JNIEXPORT void JNICALL
Java_local_djiunchained_voc_NcnnYolo_nDestroy(JNIEnv*, jclass, jlong h) {
    Ctx* c = reinterpret_cast<Ctx*>(h);
    if (c) { c->net.clear(); delete c; }
}

}  // extern "C"
