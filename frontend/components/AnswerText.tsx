"use client";

type Props = {
  text: string;
  active: number | null;
  onCite: (n: number) => void;
};

/** Renders the answer with each [n] turned into a button that jumps to source n. */
export function AnswerText({ text, active, onCite }: Props) {
  const parts = text.split(/(\[\d+\])/g);
  return (
    <p className="answer-text">
      {parts.map((part, i) => {
        const match = /^\[(\d+)\]$/.exec(part);
        if (!match) return <span key={i}>{part}</span>;
        const n = Number(match[1]);
        return (
          <button
            key={i}
            type="button"
            className={`cite${active === n ? " is-active" : ""}`}
            onClick={() => onCite(n)}
            aria-label={`Show source ${n}`}
          >
            {n}
          </button>
        );
      })}
    </p>
  );
}
