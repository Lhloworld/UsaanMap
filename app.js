let map, heatmap;

function initMap() {
  // Create base map centered on Kerala
  map = new google.maps.Map(document.getElementById("map"), {
    zoom: 7,
    center: { lat: 10.5, lng: 76.2 }, // Kerala center
    mapTypeId: "roadmap",
  });

  // Load first heatmap
  loadHeatmap();

  // Hook up dropdown and button
  document.getElementById("diseaseSelect").addEventListener("change", loadHeatmap);
  document.getElementById("loadBtn").addEventListener("click", loadHeatmap);
}

async function loadHeatmap() {
  const disease = document.getElementById("diseaseSelect").value;
  let url = "http://127.0.0.1:5000/predictions";
  if (disease) {
    url += "?disease=" + encodeURIComponent(disease);
  }

  try {
    const res = await fetch(url);
    const data = await res.json();

    // Convert predictions to heatmap points
    const heatmapData = data.map(d => ({
      location: new google.maps.LatLng(d.lat, d.lng),
      weight: d.heatmap_weight || 1
    }));

    // Remove old heatmap if exists
    if (heatmap) {
      heatmap.setMap(null);
    }

    // Add new heatmap
    heatmap = new google.maps.visualization.HeatmapLayer({
      data: heatmapData,
      radius: 30,
    });

    heatmap.setMap(map);
  } catch (err) {
    console.error("❌ Error loading heatmap:", err);
  }
}

// Initialize map when page loads
window.onload = initMap;
