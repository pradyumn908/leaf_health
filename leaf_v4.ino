/*
  LEAF DETECTOR v4 — REAL-TIME VIDEO + LABEL
  ===========================================
  Everything on ONE port (80). No cross-port issues.
  Stream path is /stream — served as relative URL.
  
  WHY v4 IS DIFFERENT:
  - Old: stream on port 81, page on port 80 → browser blocks cross-port
  - New: everything on port 80, stream runs in its own FreeRTOS task
  - Camera stays in RGB565 always, converted to JPEG per frame for stream
  - Main loop NEVER blocks

  Arduino Tools:
    Board            : ESP32S3 Dev Module
    Flash Size       : 16MB (128Mb)
    PSRAM            : OPI PSRAM
    Partition Scheme : Huge APP (3MB No OTA/1MB SPIFFS)
    USB CDC On Boot  : Enabled
  
  Library: Chirale_TensorFlowLite (only one needed)
*/

#include <Arduino.h>
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include <WiFi.h>

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"

// ── Camera pins ──────────────────────────────────────────────────────────────
#define PWDN_GPIO_NUM   -1
#define RESET_GPIO_NUM  -1
#define XCLK_GPIO_NUM   15
#define SIOD_GPIO_NUM    4
#define SIOC_GPIO_NUM    5
#define Y2_GPIO_NUM     11
#define Y3_GPIO_NUM      9
#define Y4_GPIO_NUM      8
#define Y5_GPIO_NUM     10
#define Y6_GPIO_NUM     12
#define Y7_GPIO_NUM     18
#define Y8_GPIO_NUM     17
#define Y9_GPIO_NUM     16
#define VSYNC_GPIO_NUM   6
#define HREF_GPIO_NUM    7
#define PCLK_GPIO_NUM   13

// ── Config ───────────────────────────────────────────────────────────────────
#define AP_SSID     "LeafCam"
#define AP_PASS     "12345678"
#define IMG_SIZE     96
#define ARENA_SIZE  (1500 * 1024)
#define SWAP_BYTES   true

// ── TFLite ───────────────────────────────────────────────────────────────────
static tflite::AllOpsResolver    resolver;
static const tflite::Model*      tflModel    = nullptr;
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor*             tflInput    = nullptr;
static TfLiteTensor*             tflOutput   = nullptr;

// ── Shared result ─────────────────────────────────────────────────────────────
static SemaphoreHandle_t gMux;
static char    gLabel[12]  = "STARTING";
static float   gDis = 0, gHea = 0;
static uint32_t gMs = 0;

// ── Camera mutex (inference + stream share the camera) ───────────────────────
static SemaphoreHandle_t camMux;

// ── Web server ───────────────────────────────────────────────────────────────
static WiFiServer server(80);

// ── HTML — stream src is /stream (relative, same port, no issues) ─────────────
static const char PAGE[] PROGMEM = R"RAW(<!DOCTYPE html>
<html><head>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Leaf Detector</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#000;font-family:sans-serif;
     display:flex;flex-direction:column;align-items:center}
#wrap{position:relative;width:100%;max-width:500px}
#stream{width:100%;display:block;background:#111;min-height:240px}
#badge{
  position:absolute;bottom:0;left:0;right:0;
  text-align:center;font-size:2.4rem;font-weight:900;
  padding:14px 0;letter-spacing:3px;
  text-shadow:0 2px 10px rgba(0,0,0,.9);
  pointer-events:none;
}
.HEALTHY  {background:rgba(0,160,55,.88); color:#ccffdd}
.DISEASED {background:rgba(200,0,0,.88);  color:#ffcccc}
.UNCERTAIN{background:rgba(50,50,50,.85); color:#ddd}
.STARTING {background:rgba(0,0,0,.65);    color:#888}
#info{color:#aaa;font-size:.85rem;text-align:center;padding:8px}
#tip {color:#555;font-size:.75rem;text-align:center;padding:4px 4px 10px}
</style></head><body>
<div id="wrap">
  <img id="stream" src="/stream" alt="loading...">
  <div id="badge" class="STARTING">STARTING</div>
</div>
<div id="info">connecting…</div>
<div id="tip">Hold leaf 15–25 cm from camera · bright light = better accuracy</div>
<script>
const badge=document.getElementById('badge');
const info =document.getElementById('info');
const img  =document.getElementById('stream');
img.onerror=()=>setTimeout(()=>{img.src='/stream?t='+Date.now();},1500);
async function poll(){
  try{
    const j=await (await fetch('/result',{cache:'no-store'})).json();
    badge.textContent=j.label;
    badge.className=j.label;
    const best=Math.max(j.dis,j.hea);
    info.textContent='Diseased '+j.dis.toFixed(0)+'%   Healthy '
      +j.hea.toFixed(0)+'%   '+j.ms+' ms'
      +(best<65?'  · low confidence — improve light':'');
  }catch(e){}
  setTimeout(poll,800);
}
poll();
</script></body></html>)RAW";

// ── Camera init (RGB565 always, never switches) ───────────────────────────────
bool initCamera() {
  camera_config_t c={};
  c.ledc_channel=LEDC_CHANNEL_0; c.ledc_timer=LEDC_TIMER_0;
  c.pin_d0=Y2_GPIO_NUM;  c.pin_d1=Y3_GPIO_NUM;
  c.pin_d2=Y4_GPIO_NUM;  c.pin_d3=Y5_GPIO_NUM;
  c.pin_d4=Y6_GPIO_NUM;  c.pin_d5=Y7_GPIO_NUM;
  c.pin_d6=Y8_GPIO_NUM;  c.pin_d7=Y9_GPIO_NUM;
  c.pin_xclk=XCLK_GPIO_NUM; c.pin_pclk=PCLK_GPIO_NUM;
  c.pin_vsync=VSYNC_GPIO_NUM; c.pin_href=HREF_GPIO_NUM;
  c.pin_sccb_sda=SIOD_GPIO_NUM; c.pin_sccb_scl=SIOC_GPIO_NUM;
  c.pin_pwdn=PWDN_GPIO_NUM; c.pin_reset=RESET_GPIO_NUM;
  c.xclk_freq_hz=20000000;
  c.pixel_format=PIXFORMAT_RGB565;  // always RGB565, no switching
  c.frame_size=FRAMESIZE_QVGA;      // 320x240
  c.fb_count=2;
  c.fb_location=CAMERA_FB_IN_PSRAM;
  c.grab_mode=CAMERA_GRAB_LATEST;
  esp_err_t err=esp_camera_init(&c);
  if(err!=ESP_OK){Serial.printf("Camera FAILED 0x%x\n",err);return false;}
  Serial.println("Camera OK");
  return true;
}

// ── Model init ───────────────────────────────────────────────────────────────
bool initModel() {
  tflModel=tflite::GetModel(model_data);
  if(tflModel->version()!=TFLITE_SCHEMA_VERSION){Serial.println("Schema mismatch");return false;}
  uint8_t* arena=(uint8_t*)heap_caps_malloc(ARENA_SIZE,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
  if(!arena){Serial.println("Arena malloc failed");return false;}
  static tflite::MicroInterpreter interp(tflModel,resolver,arena,ARENA_SIZE);
  interpreter=&interp;
  if(interpreter->AllocateTensors()!=kTfLiteOk){Serial.println("AllocateTensors failed");return false;}
  tflInput =interpreter->input(0);
  tflOutput=interpreter->output(0);
  Serial.printf("Model OK. Input %dx%dx%d  arena %u bytes\n",
    tflInput->dims->data[1],tflInput->dims->data[2],tflInput->dims->data[3],
    (unsigned)interpreter->arena_used_bytes());
  return true;
}

// ── Fill model input ──────────────────────────────────────────────────────────
void fillInput(camera_fb_t* fb) {
  const int W=fb->width,H=fb->height;
  const int side=min(W,H),x0=(W-side)/2,y0=(H-side)/2;
  const float is=tflInput->params.scale;
  const int   iz=tflInput->params.zero_point;
  int8_t* dst=tflInput->data.int8;
  for(int y=0;y<IMG_SIZE;y++){
    int sy=y0+(y*side)/IMG_SIZE;
    for(int x=0;x<IMG_SIZE;x++){
      int sx=x0+(x*side)/IMG_SIZE,idx=(sy*W+sx)*2;
      uint16_t p=SWAP_BYTES?((fb->buf[idx]<<8)|fb->buf[idx+1])
                            :((fb->buf[idx+1]<<8)|fb->buf[idx]);
      int r=((p>>11)&0x1F)*255/31,g=((p>>5)&0x3F)*255/63,b=(p&0x1F)*255/31;
      int o=(y*IMG_SIZE+x)*3;
      auto q=[&](int v)->int8_t{return(int8_t)constrain((int)roundf(v/is+iz),-128,127);};
      dst[o]=q(r);dst[o+1]=q(g);dst[o+2]=q(b);
    }
  }
}

// ── Inference task (Core 0) ───────────────────────────────────────────────────
void inferenceTask(void*) {
  for(;;){
    delay(100);
    xSemaphoreTake(camMux,portMAX_DELAY);
    camera_fb_t* fb=esp_camera_fb_get();
    xSemaphoreGive(camMux);
    if(fb){
      fillInput(fb);
      esp_camera_fb_return(fb);
      uint32_t t0=millis();
      if(interpreter->Invoke()==kTfLiteOk){
        float os=tflOutput->params.scale;
        int   oz=tflOutput->params.zero_point;
        float d=(tflOutput->data.int8[0]-oz)*os;
        float h=(tflOutput->data.int8[1]-oz)*os;
        float best=max(d,h);
        const char* lbl=best<0.65f?"UNCERTAIN":(h>d?"HEALTHY":"DISEASED");
        uint32_t ms=millis()-t0;
        xSemaphoreTake(gMux,portMAX_DELAY);
        strlcpy(gLabel,lbl,12);gDis=d*100;gHea=h*100;gMs=ms;
        xSemaphoreGive(gMux);
        Serial.printf("%-9s  dis %.0f%%  hea %.0f%%  [%u ms]\n",
                      lbl,d*100,h*100,(unsigned)ms);
      }
    }
    delay(900);
  }
}

// ── Stream task — spawned per client, runs until client disconnects ───────────
void streamTask(void* arg) {
  WiFiClient* cl=(WiFiClient*)arg;
  Serial.println("Stream started");
  while(cl->connected()){
    xSemaphoreTake(camMux,portMAX_DELAY);
    camera_fb_t* fb=esp_camera_fb_get();
    xSemaphoreGive(camMux);
    if(!fb){delay(30);continue;}
    uint8_t* jpg=nullptr; size_t jlen=0;
    bool ok=frame2jpg(fb,80,&jpg,&jlen);
    esp_camera_fb_return(fb);
    if(ok && jpg){
      cl->printf("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n",(unsigned)jlen);
      cl->write(jpg,jlen);
      cl->print("\r\n");
      free(jpg);
    }
    delay(40); // ~25 fps
  }
  Serial.println("Stream ended");
  cl->stop();
  delete cl;
  vTaskDelete(nullptr);
}

// ── Serve the HTML page ───────────────────────────────────────────────────────
void sendPage(WiFiClient& cl){
  uint16_t len=strlen_P(PAGE);
  cl.printf("HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: %u\r\n\r\n",(unsigned)len);
  char buf[256];
  for(uint16_t pos=0;pos<len;){
    uint16_t n=min((uint16_t)255,(uint16_t)(len-pos));
    memcpy_P(buf,PAGE+pos,n);buf[n]=0;cl.print(buf);pos+=n;
  }
}

// ── Serve /result JSON ────────────────────────────────────────────────────────
void sendResult(WiFiClient& cl){
  char json[100];
  xSemaphoreTake(gMux,portMAX_DELAY);
  snprintf(json,sizeof(json),
    "{\"label\":\"%s\",\"dis\":%.1f,\"hea\":%.1f,\"ms\":%u}",
    gLabel,gDis,gHea,(unsigned)gMs);
  xSemaphoreGive(gMux);
  cl.printf("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            "Content-Length: %u\r\nAccess-Control-Allow-Origin: *\r\n\r\n%s",
            (unsigned)strlen(json),json);
}

// ── Setup ─────────────────────────────────────────────────────────────────────
void setup(){
  Serial.begin(115200); delay(1500);
  Serial.println("\n=== Leaf Detector v4 ===");
  if(!psramFound()){Serial.println("PSRAM missing! Set OPI PSRAM in Tools.");for(;;)delay(1000);}
  if(!initCamera()) for(;;)delay(1000);
  if(!initModel())  for(;;)delay(1000);

  WiFi.softAP(AP_SSID,AP_PASS);
  delay(500);
  Serial.println("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
  Serial.println(" Phone WiFi  → LeafCam  pw:12345678");
  Serial.println(" Phone Chrome→ http://192.168.4.1 ");
  Serial.println("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");

  gMux  =xSemaphoreCreateMutex();
  camMux=xSemaphoreCreateMutex();
  xTaskCreatePinnedToCore(inferenceTask,"infer",8192,nullptr,1,nullptr,0);
  server.begin();
  Serial.println("Ready.");
}

// ── Loop (Core 1) — never blocks ─────────────────────────────────────────────
void loop(){
  WiFiClient cl=server.available();
  if(!cl){delay(5);return;}

  // read request line
  String req=cl.readStringUntil('\n');
  // drain all headers
  while(cl.available()){if(cl.readStringUntil('\n')=="\r")break;}

  if(req.startsWith("GET /stream")){
    // send MJPEG headers, then hand off to a dedicated task
    cl.println("HTTP/1.1 200 OK");
    cl.println("Content-Type: multipart/x-mixed-replace; boundary=frame");
    cl.println("Cache-Control: no-store");
    cl.println("Connection: keep-alive");
    cl.println();
    WiFiClient* heapCl=new WiFiClient(cl);
    xTaskCreatePinnedToCore(streamTask,"stream",8192,heapCl,1,nullptr,1);
  }
  else if(req.startsWith("GET /result")){
    sendResult(cl);
    cl.stop();
  }
  else{
    sendPage(cl);
    cl.stop();
  }
}
