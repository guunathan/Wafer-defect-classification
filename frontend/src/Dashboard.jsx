import { pct } from "./api.js";

// ข้อความสถานะ
const STATES = { waiting: "ยังไม่ได้เทรน", training: "กำลังเทรน", done: "เทรนเสร็จแล้ว", error: "เกิดข้อผิดพลาด", stopped: "หยุดกลางคัน" };
const PHASES = { features: "กำลังสกัด feature", train: "กำลังเทรน", evaluate: "กำลังวัดผลสุดท้าย" };

// คอลัมน์ของตารางเปรียบเทียบ
const COLUMNS = [
  ["Accuracy", (r) => pct(r.accuracy)],
  ["Macro-F1", (r) => pct(r.macro_f1)],
  ["Precision", (r) => pct(r.precision)],
  ["Recall", (r) => pct(r.recall)],
  ["mAP50", (r) => pct(r.map50)],
  ["IoU", (r) => pct(r.iou)],
  ["ms/รูป", (r) => r.ms_per_image?.toFixed(0) ?? "–"],
  ["พารามิเตอร์", (r) => (r.params_m == null ? "–" : r.params_m.toFixed(1) + "M")],
];

// แถบความคืบหน้า
function Progress({ name, status: s }) {
  const inEpoch = s.steps ? s.step / s.steps : 1;
  const single = s.phase === "features" || s.phase === "evaluate";
  return (
    <>
      <progress aria-label={`ความคืบหน้าของ ${name}`} max={single ? 1 : s.epochs}
        value={single ? inEpoch : Math.max(0, s.epoch - 1 + inEpoch)} />
      <p className="numbers">epoch {s.epoch}/{s.epochs}{s.steps ? ` · ${s.step}/${s.steps}` : ""}</p>
    </>
  );
}

// การ์ดของแต่ละโมเดล
function TrainingCard({ model }) {
  const { status, epochs, name } = model;
  const last = epochs.at(-1);
  const training = status.state === "training";
  return (
    <div className="card">
      <strong>{name}</strong>
      <p>{training ? PHASES[status.phase] ?? STATES.training : STATES[status.state]}</p>
      {training && <Progress name={name} status={status} />}
      {status.state === "error" && <p>{status.message}</p>}
      {last && (
        <p className="numbers">
          ล่าสุด epoch {last.epoch}: loss {last.loss.toFixed(3)} · acc {pct(last.accuracy)} · F1 {pct(last.macro_f1)}
        </p>
      )}
    </div>
  );
}

// ผลการเทรนและตารางเปรียบเทียบ
export default function Dashboard({ status }) {
  const { models, active, test } = status;
  return (
    <section>
      <h2>ผลการเทรน</h2>
      <div className="training">{models.map((m) => <TrainingCard key={m.key} model={m} />)}</div>
      <h2>เปรียบเทียบโมเดล (validate set)</h2>
      <div className="scroll">
        <table>
          <thead><tr><th>โมเดล</th>{COLUMNS.map(([title]) => <th key={title}>{title}</th>)}</tr></thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.key} className={m.key === active ? "best" : undefined}>
                <td>{m.name}{m.key === active && " ★"}</td>
                {COLUMNS.map(([title, value]) => <td key={title}>{value(m.result ?? {})}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">
        เลือกโมเดลหลักจาก Macro-F1 เพราะ label 3 มีถึง 87% ของข้อมูล ถ้าตอบ 3 ทุกรูปก็ได้ accuracy 87% แล้ว{" "}
        Macro-F1, Precision และ Recall เฉลี่ยจาก label 1, 3, 4, 6 ส่วน label 2 และ 5 มีใน validate แค่ชุดละ 1 รูป จึงไม่นำมาเฉลี่ย
      </p>
      {test && (
        <p className="note">
          ผลบน test set ของ {test.name} (วัดครั้งเดียว): accuracy {pct(test.accuracy)}, macro-F1 {pct(test.macro_f1)}
        </p>
      )}
    </section>
  );
}
