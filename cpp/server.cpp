// เว็บ local สุ่มรูป (C++) ทำงานเหมือน python/server.py ทุกขั้น
//
// รันจากโฟลเดอร์ random-image-web หลัง build แล้ว (ดู README.md)
// ถ้ารูปอยู่ที่อื่น ใส่ path ของโฟลเดอร์รูปต่อท้ายคำสั่ง
#include "third_party/httplib.h"  // ไลบรารีสำเร็จรูปสำหรับทำ web server

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

const int PORT = 8001;

void send_file(const fs::path& file, const std::string& content_type, httplib::Response& res) {
    std::ifstream in(file, std::ios::binary);
    if (!in) {
        res.status = 500;
        return;
    }
    std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    res.set_header("Cache-Control", "no-store");
    res.set_content(body, content_type);
}

int main(int argc, char* argv[]) {
    // 1) หาโฟลเดอร์รูป: ใช้ path ที่ใส่ต่อท้ายคำสั่ง ถ้าไม่ใส่ใช้ data/images
    fs::path image_dir = argc > 1 ? argv[1] : "data/images";

    // 2) เก็บรายชื่อไฟล์ .jpg ทั้งหมดไว้ครั้งเดียวตอนเริ่มโปรแกรม
    std::vector<fs::path> images;
    std::error_code error;
    for (const auto& entry : fs::directory_iterator(image_dir, error)) {
        if (entry.path().extension() == ".jpg") images.push_back(entry.path());
    }

    if (!fs::exists("index.html")) {
        std::cerr << "index.html not found. Run this from the random-image-web folder.\n";
        return 1;
    }
    if (images.empty()) {
        std::cerr << "No .jpg files found. Put the data folder here, or pass the images folder path.\n";
        return 1;
    }

    // 3) กำหนดว่า browser ขออะไรมา แล้วส่งอะไรกลับ
    httplib::Server server;
    server.Get("/", [](const httplib::Request&, httplib::Response& res) {
        send_file("index.html", "text/html; charset=utf-8", res);
    });
    server.Get("/random", [&images](const httplib::Request&, httplib::Response& res) {
        // thread_local: แต่ละ thread มีตัวสุ่มของตัวเอง จึงไม่แย่งกันใช้
        thread_local std::mt19937 rng(std::random_device{}());
        std::uniform_int_distribution<size_t> pick(0, images.size() - 1);
        send_file(images[pick(rng)], "image/jpeg", res);  // สุ่ม 1 รูป
    });

    // 4) เปิด server ที่ 127.0.0.1 คือเข้าได้จากเครื่องนี้เท่านั้น
    if (!server.bind_to_port("127.0.0.1", PORT)) {
        std::cerr << "Cannot use port " << PORT << ". Is another copy already running?\n";
        return 1;
    }
    std::cout << "Found " << images.size() << " images\n"
              << "Open http://127.0.0.1:" << PORT << "  (press Ctrl+C to stop)" << std::endl;
    server.listen_after_bind();
}
