export default function ImageUploader({ previewUrl, selectedFile, onFileChange, onSubmit, loading }) {
  const handleInputChange = (event) => {
    const file = event.target.files?.[0] ?? null;
    onFileChange(file);
  };

  return (
    <div className="uploader">
      <label className="upload-box">
        <input type="file" accept="image/*" onChange={handleInputChange} />
        <span>{selectedFile ? "Cambiar imagen" : "Seleccionar imagen"}</span>
      </label>

      {selectedFile && (
        <div className="preview-card">
          <img src={previewUrl} alt="Vista previa del residuo" className="preview-image" />
          <p>{selectedFile.name}</p>
        </div>
      )}

      <button className="primary-button" type="button" onClick={onSubmit} disabled={loading}>
        {loading ? "Analizando..." : "Clasificar residuo"}
      </button>
    </div>
  );
}

