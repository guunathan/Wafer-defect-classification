import { useEffect, useState } from "react";
import { getStatus } from "./api.js";
import Dashboard from "./Dashboard.jsx";
import Inspector from "./Inspector.jsx";

export default function App() {
  const [status, setStatus] = useState(null);

  // ถามผลการเทรนทุก 2 วินาที
  useEffect(() => {
    let timer, stopped = false;
    async function refresh() {
      try {
        const data = await getStatus();
        if (!stopped) setStatus(data);
      } catch { /* server ปิดอยู่ รอบหน้าลองใหม่ */ }
      if (!stopped) timer = setTimeout(refresh, 2000);
    }
    refresh();
    return () => { stopped = true; clearTimeout(timer); };
  }, []);

  const active = status?.models.find((m) => m.key === status.active);
  const done = status?.models.filter((m) => m.result).length;

  return (
    <main>
      {status && (
        <p className="active">
          โมเดลที่ใช้อยู่: <strong>{active ? active.name : "ยังไม่มี (รอเทรนเสร็จ)"}</strong>
          {active && ` ดีที่สุดจาก ${done} โมเดลที่เทรนเสร็จ`}
        </p>
      )}
      <Inspector classes={status?.classes ?? {}} />
      {status && <Dashboard status={status} />}
    </main>
  );
}
