import { percentage } from "../utils/formatters";

export default function PredictionResult({ loading, result, emptyMessage }) {
  if (loading) {
    return <div className="status-card">Procesando imagen y consultando el modelo...</div>;
  }

  if (!result) {
    return <div className="status-card">{emptyMessage}</div>;
  }

  return (
    <div className="result-card">
      <h2>Resultado de la predicción</h2>
      <div className="result-highlight">
        <p className="result-category">{result.categoria_es}</p>
        <p className="result-confidence">Confianza: {percentage(result.confianza)}</p>
      </div>
      <p className="recommendation">{result.recomendacion}</p>

      {result.top_predictions?.length > 0 && (
        <div className="ranking">
          <h3>Predicciones destacadas</h3>
          <ul>
            {result.top_predictions.map((prediction) => (
              <li key={prediction.categoria}>
                <span>{prediction.categoria_es}</span>
                <strong>{percentage(prediction.confianza)}</strong>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
