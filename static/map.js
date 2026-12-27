// If the map library cannot load (offline), the latitude/longitude boxes still work.
if (window.L) {
  const field = id => document.getElementById(id);
  const point = who => [Number(field(who + "_lat").value), Number(field(who + "_lon").value)];
  const map = L.map("map").setView(point("restaurant"), 12);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",
              { attribution: "&copy; OpenStreetMap contributors" }).addTo(map);
  const markers = {};
  for (const who of ["restaurant", "customer"]) {
    markers[who] = L.marker(point(who)).addTo(map).bindTooltip(who, { permanent: true });
  }
  let next = "restaurant";
  map.on("click", e => {
    field(next + "_lat").value = e.latlng.lat.toFixed(5);
    field(next + "_lon").value = e.latlng.lng.toFixed(5);
    markers[next].setLatLng(e.latlng);
    next = next === "restaurant" ? "customer" : "restaurant";
  });
} else {
  document.getElementById("map").hidden = true;
  document.getElementById("hint").textContent = "Map unavailable: type the coordinates below.";
}
