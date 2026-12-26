export function createRecorder({ onTick, onError }) {
  let mediaRecorder = null;
  let stream = null;
  let chunks = [];
  let timer = null;
  let startMs = 0;

  function formatTime(sec) {
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  function isRecording() {
    return mediaRecorder !== null && mediaRecorder.state === "recording";
  }

  function cleanup() {
    if (timer) {
      clearInterval(timer);
      timer = null;
    }
    if (stream) {
      stream.getTracks().forEach((tr) => tr.stop());
      stream = null;
    }
    mediaRecorder = null;
  }

  async function start() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const err = new Error("mic_denied");
      err.code = "mic_denied";
      if (onError) onError(err);
      throw err;
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch {
      const err = new Error("mic_denied");
      err.code = "mic_denied";
      if (onError) onError(err);
      throw err;
    }

    chunks = [];
    const preferred = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? "audio/webm;codecs=opus"
      : undefined;
    mediaRecorder = preferred
      ? new MediaRecorder(stream, { mimeType: preferred })
      : new MediaRecorder(stream);

    mediaRecorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) chunks.push(ev.data);
    };

    startMs = Date.now();
    if (onTick) onTick(formatTime(0));
    timer = setInterval(() => {
      if (onTick) onTick(formatTime((Date.now() - startMs) / 1000));
    }, 250);

    mediaRecorder.start();
  }

  function stop() {
    return new Promise((resolve) => {
      if (!mediaRecorder || mediaRecorder.state === "inactive") {
        cleanup();
        resolve(null);
        return;
      }
      mediaRecorder.onstop = () => {
        const mime = (mediaRecorder && mediaRecorder.mimeType) || "audio/webm";
        const ext = mime.includes("ogg") ? "ogg" : mime.includes("mp4") ? "m4a" : "webm";
        const blob = new Blob(chunks, { type: mime });
        const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
        const file = new File([blob], `kayit-${stamp}.${ext}`, { type: mime });
        cleanup();
        resolve(file);
      };
      mediaRecorder.stop();
    });
  }

  return { start, stop, isRecording };
}
