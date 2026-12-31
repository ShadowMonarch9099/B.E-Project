import Link from "next/link";

export default function NotFound() {
  return (
    <main className="fullpage">
      <h1>This page does not exist</h1>
      <p className="lede">The address may be mistyped.</p>
      <Link className="btn btn--solid" href="/">
        Go to your documents
      </Link>
    </main>
  );
}
