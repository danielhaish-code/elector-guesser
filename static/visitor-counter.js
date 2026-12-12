async function updateVisitorCount() {
  const counter = document.getElementById("visitor-count");
  if (!counter) return;

  try {
    const response = await fetch("/api/visitor-count");
    if (!response.ok) throw new Error(`Request failed (${response.status})`);
    const data = await response.json();
    if (!Number.isInteger(data.visitors) || data.visitors < 0) {
      throw new Error("Visitor count response was invalid");
    }
    counter.textContent = `Visitors this run: ${data.visitors}`;
  } catch (error) {
    counter.textContent = "Visitor count unavailable";
    console.error("Visitor count could not be loaded:", error);
  }
}

updateVisitorCount();
