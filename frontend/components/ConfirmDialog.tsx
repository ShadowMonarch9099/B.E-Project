"use client";

import { useEffect, useRef } from "react";

export interface Confirm {
  title: string;
  body: string;
  action: string; // the label of the button that goes ahead
  onConfirm: () => void;
}

/** Asks before something is deleted. Escape, the backdrop and Cancel all keep things as they are. */
export default function ConfirmDialog({ ask, onClose }: { ask: Confirm; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    ref.current?.showModal(); // a native modal: the page behind is inert and focus returns on close
  }, []);
  return (
    <dialog ref={ref} className="confirm" aria-labelledby="confirm-title" onClose={onClose}
            onClick={(e) => e.target === ref.current && ref.current?.close()}>
      <div className="confirm__body">
        <h2 id="confirm-title">{ask.title}</h2>
        <p>{ask.body}</p>
        <div className="confirm__actions">
          <button type="button" className="btn" autoFocus onClick={() => ref.current?.close()}>
            Cancel
          </button>
          <button
            type="button"
            className="btn btn--solid"
            onClick={() => {
              ref.current?.close();
              ask.onConfirm();
            }}
          >
            {ask.action}
          </button>
        </div>
      </div>
    </dialog>
  );
}
