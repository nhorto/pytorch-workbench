import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { WbProvider } from "./api/react";
import "./styles/tokens.css";
import "./styles/app.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <WbProvider>
      <App />
    </WbProvider>
  </StrictMode>,
);
