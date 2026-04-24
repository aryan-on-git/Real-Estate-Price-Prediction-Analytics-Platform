import { useEffect, useState } from "react";
import api from "./api";

const initialFormData = {
  city: "Austin",
  neighborhood: "Downtown",
  property_type: "Condo",
  condition: "Good",
  sqft: 1200,
  bedrooms: 2,
  bathrooms: 2,
  lot_size: 1800,
  year_built: 2012,
  distance_city_center_km: 4.2,
  nearby_schools_rating: 8.1,
};

const cityOptions = ["Austin", "Seattle", "Boston", "Denver"];
const neighborhoodOptions = ["Downtown", "Midtown", "Suburban", "Riverside"];
const propertyTypeOptions = ["Apartment", "Condo", "House", "Townhouse"];
const conditionOptions = ["Poor", "Fair", "Good", "Excellent"];

function App() {
  const [formData, setFormData] = useState(initialFormData);
  const [prediction, setPrediction] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    const getMetrics = async () => {
      try {
        const response = await api.get("/model-metrics");
        setMetrics(response.data);
      } catch {
        setMetrics(null);
      }
    };

    getMetrics();
  }, []);

  const handleChange = (event) => {
    const { name, value } = event.target;
    setFormData((previous) => ({
      ...previous,
      [name]: ["city", "neighborhood", "property_type", "condition"].includes(name)
        ? value
        : Number(value),
    }));
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    setLoading(true);
    setError("");

    try {
      const response = await api.post("/predict", formData);
      setPrediction(response.data);
    } catch (apiError) {
      setPrediction(null);
      setError(
        apiError.response?.data?.error ||
          "Prediction failed. Verify backend is running and model is trained."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page-shell">
      <div className="aurora" />
      <header className="hero">
        <p className="eyebrow">ML + Analytics + API</p>
        <h1>Real Estate Price Prediction Platform</h1>
        <p className="subtitle">
          Interactive valuation engine powered by a tuned regression pipeline and live Flask API.
        </p>
      </header>

      <main className="layout-grid">
        <section className="card form-card">
          <h2>Property Input</h2>
          <form onSubmit={handleSubmit} className="prediction-form">
            <label>
              City
              <select name="city" value={formData.city} onChange={handleChange}>
                {cityOptions.map((city) => (
                  <option key={city} value={city}>
                    {city}
                  </option>
                ))}
              </select>
            </label>

            <label>
              Neighborhood
              <select
                name="neighborhood"
                value={formData.neighborhood}
                onChange={handleChange}
              >
                {neighborhoodOptions.map((value) => (
                  <option key={value} value={value}>
                    {value}
                  </option>
                ))}
              </select>
            </label>

            <label>
              Property Type
              <select
                name="property_type"
                value={formData.property_type}
                onChange={handleChange}
              >
                {propertyTypeOptions.map((value) => (
                  <option key={value} value={value}>
                    {value}
                  </option>
                ))}
              </select>
            </label>

            <label>
              Condition
              <select name="condition" value={formData.condition} onChange={handleChange}>
                {conditionOptions.map((value) => (
                  <option key={value} value={value}>
                    {value}
                  </option>
                ))}
              </select>
            </label>

            <label>
              Square Feet
              <input type="number" name="sqft" value={formData.sqft} onChange={handleChange} min="300" />
            </label>

            <label>
              Bedrooms
              <input
                type="number"
                name="bedrooms"
                value={formData.bedrooms}
                onChange={handleChange}
                min="1"
                max="10"
              />
            </label>

            <label>
              Bathrooms
              <input
                type="number"
                name="bathrooms"
                value={formData.bathrooms}
                onChange={handleChange}
                step="0.5"
                min="1"
              />
            </label>

            <label>
              Lot Size (sqft)
              <input type="number" name="lot_size" value={formData.lot_size} onChange={handleChange} min="200" />
            </label>

            <label>
              Year Built
              <input
                type="number"
                name="year_built"
                value={formData.year_built}
                onChange={handleChange}
                min="1900"
                max="2026"
              />
            </label>

            <label>
              Distance to Center (km)
              <input
                type="number"
                name="distance_city_center_km"
                value={formData.distance_city_center_km}
                onChange={handleChange}
                step="0.1"
                min="0"
              />
            </label>

            <label>
              School Rating (0-10)
              <input
                type="number"
                name="nearby_schools_rating"
                value={formData.nearby_schools_rating}
                onChange={handleChange}
                step="0.1"
                min="0"
                max="10"
              />
            </label>

            <button type="submit" disabled={loading}>
              {loading ? "Running Prediction..." : "Predict Price"}
            </button>
          </form>
        </section>

        <section className="card output-card">
          <h2>Prediction Output</h2>
          {error && <p className="error-text">{error}</p>}

          {prediction ? (
            <div className="result-block">
              <p className="result-label">Estimated Market Value</p>
              <p className="result-value">
                {new Intl.NumberFormat("en-US", {
                  style: "currency",
                  currency: "USD",
                  maximumFractionDigits: 0,
                }).format(prediction.predicted_price)}
              </p>
            </div>
          ) : (
            <p className="empty-hint">Submit property details to generate a live estimate.</p>
          )}

          <div className="metrics-block">
            <h3>Model Diagnostics</h3>
            {metrics ? (
              <ul>
                <li>MAE: {metrics.mae}</li>
                <li>RMSE: {metrics.rmse}</li>
                <li>R2: {metrics.r2}</li>
                <li>Train Rows: {metrics.training_rows}</li>
                <li>Test Rows: {metrics.testing_rows}</li>
              </ul>
            ) : (
              <p className="empty-hint">Metrics unavailable until training completes.</p>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;
