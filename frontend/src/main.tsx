import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import { AppRoutes, Providers, createQueryClient } from "./App";
import "./index.css";
import { LangProvider } from "./i18n";
import { ThemeProvider } from "./lib/theme";

const client = createQueryClient();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ThemeProvider>
      <Providers client={client}>
        <LangProvider>
          <BrowserRouter>
            <AppRoutes />
          </BrowserRouter>
        </LangProvider>
      </Providers>
    </ThemeProvider>
  </StrictMode>,
);
