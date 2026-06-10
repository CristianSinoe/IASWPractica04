import { useState } from "react";
import Header from "../components/Header";
import ImageUploader from "../components/ImageUploader";
import PredictionResult from "../components/PredictionResult";
import InfoCard from "../components/InfoCard";
import { predictWaste } from "../services/api";

const initialState = {
  loading: false,
  error: "",
  result: null,
};

export default function HomePage() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [state, setState] = useState(initialState);

  const handleFileChange = (file) => {
    setSelectedFile(file);
    setPreviewUrl(file ? URL.createObjectURL(file) : "");
    setState(initialState);
  };

  const handleSubmit = async () => {
    if (!selectedFile) {
      setState({ loading: false, error: "Selecciona una imagen antes de continuar.", result: null });
      return;
    }

    setState({ loading: true, error: "", result: null });
    try {
      const result = await predictWaste(selectedFile);
      setState({ loading: false, error: "", result });
    } catch (error) {
      setState({
        loading: false,
        error: error.message || "No se pudo obtener una predicción.",
        result: null,
      });
    }
  };

  return (
    <div className="app-shell">
      <Header />
      <main className="layout">
        <section className="panel hero-panel">
          <InfoCard
            title="Sube una imagen"
            description="Analiza residuos reciclables y obtén una recomendación clara en español."
          />
          <ImageUploader
            previewUrl={previewUrl}
            selectedFile={selectedFile}
            onFileChange={handleFileChange}
            onSubmit={handleSubmit}
            loading={state.loading}
          />
          {!selectedFile && <p className="hint">Aún no has seleccionado ninguna imagen.</p>}
          {state.error && <p className="error-message">{state.error}</p>}
        </section>

        <section className="panel">
          <PredictionResult
            loading={state.loading}
            result={state.result}
            emptyMessage="Cuando envíes una imagen, aquí verás la categoría, la confianza y la recomendación."
          />
        </section>
      </main>
    </div>
  );
}
