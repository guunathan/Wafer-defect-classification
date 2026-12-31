import { useEffect, useState } from "react";
import { getRandom, imageUrl, pct, predict, scoreCam } from "./api.js";

// ข้อความ error
const ERRORS = {
  no_model: "ยังไม่มีโมเดลที่เทรนเสร็จ จึงแสดงได้แค่รูป",
  server_error: "โมเดลทำงานไม่สำเร็จ ดูสาเหตุได้ใน Terminal",
};
const errorText = (e) => ERRORS[e.message] ?? "โหลดไม่ได้ ตรวจว่าโปรแกรมใน Terminal ยังทำงานอยู่ แล้วกดใหม่";

// ภาพหมุนพร้อมจับเวลา
function Loading({ text }) {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const start = performance.now();
    const timer = setInterval(() => setSeconds((performance.now() - start) / 1000), 100);
    return () => clearInterval(timer);
  }, []);
  return (
    <div className="loading">
      <div className="spinner" />
      <div role="status">{text}</div>
      <div className="numbers">{seconds.toFixed(1)} วินาที</div>
    </div>
  );
}

// ผลทำนาย
function Result({ answer, classes }) {
  const name = (label) => `${label} ${classes[label] ?? ""}`.trim();
  const right = answer.true_label === answer.label;
  return (
    <p className="result" aria-live="polite">
      <strong>ทำนายว่า: {name(answer.label)}</strong> (มั่นใจ {pct(answer.confidence)})<br />
      {answer.true_label && (
        <>
          <span className={right ? "right" : "wrong"}>
            {right ? "✓ ตรงกับ label จริง" : `✗ label จริงคือ ${name(answer.true_label)}`}
          </span><br />
        </>
      )}
      ใช้เวลารวม {answer.seconds.toFixed(2)} วินาที (โมเดลคำนวณ {answer.ms.toFixed(0)} ms)
    </p>
  );
}

// สุ่มรูป ทำนาย และแสดง heat-map
export default function Inspector({ classes }) {
  const [file, setFile] = useState(null);
  const [answer, setAnswer] = useState(null);
  // heat-map แยกตาม layer
  const [heats, setHeats] = useState({});
  const [layer, setLayer] = useState(null);
  // งานที่กำลังทำ: predict หรือ cam
  const [busy, setBusy] = useState(null);
  const [error, setError] = useState("");
  const [camError, setCamError] = useState("");

  // ขอ heat-map ของ layer
  async function showLayer(name, target, label) {
    setLayer(name);
    setCamError("");
    setBusy("cam");
    try {
      const url = await scoreCam(target, label, name);
      setHeats((old) => ({ ...old, [name]: url }));
    } catch (e) {
      setCamError(errorText(e));
    }
  }

  // กดปุ่มสุ่มรูป
  async function pick() {
    setBusy("predict");
    setError("");
    setCamError("");
    setAnswer(null);
    setLayer(null);
    Object.values(heats).forEach(URL.revokeObjectURL);
    setHeats({});
    try {
      const picked = await getRandom();
      setFile(picked.file);
      const start = performance.now();
      const result = await predict(picked.file);
      setAnswer({ ...result, seconds: (performance.now() - start) / 1000 });
      if (result.cam) await showLayer(result.cam.default, picked.file, result.label);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(null);
    }
  }

  // เปลี่ยน layer (มีแล้วไม่โหลดซ้ำ)
  async function changeLayer(name) {
    if (heats[name]) {
      setCamError("");
      setLayer(name);
      return;
    }
    await showLayer(name, file, answer.label);
    setBusy(null);
  }

  return (
    <section>
      {file && (
        <div className="pair">
          <figure>
            <div className="frame">
              <img src={imageUrl(file)} alt="รูปที่สุ่มได้" />
              {busy === "predict" && <Loading text="โมเดลกำลังวิเคราะห์" />}
            </div>
            <figcaption>รูปที่สุ่มได้</figcaption>
          </figure>
          <figure>
            <div className="frame">
              {heats[layer] && <img src={heats[layer]} alt={`Score-CAM ของ layer ${layer}`} />}
              {busy === "cam" && <Loading text="กำลังสร้าง heat-map" />}
              {!busy && camError && <p className="wrong">{camError}</p>}
              {!busy && answer && !answer.cam && <p>โมเดลนี้ยังไม่รองรับ Score-CAM</p>}
            </div>
            <figcaption>
              จุดที่โมเดลมอง (Score-CAM)
              <span className="scale">น้อย <i /> มาก</span>
            </figcaption>
          </figure>
        </div>
      )}
      {answer?.cam && (
        <div className="layers" role="group" aria-label="เลือก layer">
          layer:
          {answer.cam.layers.map((name) => (
            <button key={name} aria-pressed={name === layer} disabled={!!busy} onClick={() => changeLayer(name)}>{name}</button>
          ))}
        </div>
      )}
      {answer && <Result answer={answer} classes={classes} />}
      {answer?.label === 6 && answer.cam && <p className="note">label 6 คือไม่เห็นตำหนิ จึงไม่มีจุดที่ heat-map ควรชี้</p>}
      {error && <p role="alert">{error}</p>}
      <button className="random" disabled={!!busy} onClick={pick}>สุ่มรูป</button>
    </section>
  );
}
