import { CaseDetail, Editor, imageUrl } from "./types";
import { Canvas, Panel, Split } from "./parts";

export function ViewOnly({
  d,
  e,
  info,
}: {
  d: CaseDetail;
  e: Extract<Editor, { kind: "view" }>;
  info: Panel;
}) {
  return (
    <Split
      main={
        e.picture ? (
          <Canvas src={imageUrl(d.id, e.picture.path)} size={e.picture.size} />
        ) : null
      }
      side={
        <div className="flex flex-col gap-1">
          <span className="text-muted-foreground">
            Key (no editor yet: edit case.yaml)
          </span>
          <pre className="m-0 overflow-x-auto text-[11px] whitespace-pre-wrap">
            {d.key_text}
          </pre>
        </div>
      }
      info={info}
    />
  );
}

// --- one case ---------------------------------------------------------------
