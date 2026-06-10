export default function InfoCard({ title, description }) {
  return (
    <div className="info-card">
      <h2>{title}</h2>
      <p>{description}</p>
    </div>
  );
}

