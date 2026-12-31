"use client";

export default function ErrorPage({ reset }: { error: Error; reset: () => void }) {
  return (
    <main className="fullpage">
      <h1>Something went wrong</h1>
      <p className="lede">Your documents are safe. Try again, and reload the page if it happens twice.</p>
      <button type="button" className="btn btn--solid" onClick={reset}>
        Try again
      </button>
    </main>
  );
}
