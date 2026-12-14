// Numbers as the Qt app shows them.

const trim = (value: number, digits: number) => String(+value.toPrecision(digits));

export function length(metres: number | null | undefined): string {
  if (metres == null) return "–";
  const size = Math.abs(metres);
  if (size >= 1e-3) return `${trim(metres * 1e3, 4)} mm`;
  if (size >= 1e-6 || size === 0) return `${trim(metres * 1e6, 4)} µm`;
  return `${trim(metres * 1e9, 4)} nm`;
}

export function current(amps: number | null | undefined): string {
  if (amps == null) return "–";
  if (amps >= 1e-6) return `${trim(amps * 1e6, 3)} µA`;
  if (amps >= 1e-9) return `${trim(amps * 1e9, 3)} nA`;
  return `${trim(amps * 1e12, 3)} pA`;
}

export function voltage(volts: number | null | undefined): string {
  if (volts == null) return "–";
  return volts >= 1000 ? `${trim(volts / 1000, 3)} kV` : `${trim(volts, 3)} V`;
}

export function angle(radians: number | null | undefined): string {
  if (radians == null) return "–";
  return `${((radians * 180) / Math.PI).toFixed(1)}°`;
}

export function seconds(value: number | null | undefined): string {
  if (value == null) return "–";
  if (value >= 1) return `${trim(value, 3)} s`;
  if (value >= 1e-3) return `${trim(value * 1e3, 3)} ms`;
  return `${trim(value * 1e6, 3)} µs`;
}

export function ago(iso: string | null | undefined, now = Date.now()): string {
  if (!iso) return "";
  const s = Math.max(0, (now - new Date(iso).getTime()) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
}

/** How long something took: "45 s", "4 min 5 s", "25 min", "2 h 5 min". */
export function duration(seconds: number | null | undefined): string {
  if (seconds == null) return "–";
  const s = Math.round(seconds);
  if (s < 60) return `${s} s`;
  if (s < 3600) {
    const m = Math.floor(s / 60);
    return m < 10 && s % 60 ? `${m} min ${s % 60} s` : `${Math.round(s / 60)} min`;
  }
  const m = Math.round(s / 60);
  return m % 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${m / 60} h`;
}

export function bytes(size: number | null | undefined): string {
  if (size == null) return "";
  if (size < 1024) return `${size} B`;
  if (size < 1024 ** 2) return `${(size / 1024).toFixed(1)} KB`;
  if (size < 1024 ** 3) return `${(size / 1024 ** 2).toFixed(1)} MB`;
  return `${(size / 1024 ** 3).toFixed(2)} GB`;
}

/** A time as the server sends it: an ISO string or seconds since the epoch. */
type Time = string | number | null | undefined;

function date(t: Time): Date | null {
  if (t == null || t === "") return null;
  const d = new Date(typeof t === "number" ? t * 1000 : t);
  return Number.isNaN(d.getTime()) ? null : d;
}

/** "05:52", in this browser's zone; *short* is always the 24 hour clock, with no AM or PM. */
export function clock(t: Time, short = false): string {
  return (
    date(t)?.toLocaleTimeString(undefined, {
      hour: "2-digit",
      minute: "2-digit",
      ...(short ? { hour12: false } : {}),
    }) ?? ""
  );
}

/** "21 Oct 2026, 05:52", in this browser's zone. */
export function when(t: Time): string {
  return (
    date(t)?.toLocaleString(undefined, {
      day: "numeric",
      month: "short",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    }) ?? ""
  );
}

/** "Today", else "21 Oct" (with the year when it is not this one), in this browser's zone. */
export function day(t: Time): string {
  const d = date(t);
  if (!d) return "";
  const now = new Date();
  if (d.toDateString() === now.toDateString()) return "Today";
  return d.toLocaleDateString(undefined, {
    day: "numeric",
    month: "short",
    ...(d.getFullYear() === now.getFullYear() ? {} : { year: "numeric" }),
  });
}
