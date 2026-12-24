import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { RouterProvider, createBrowserRouter } from "react-router-dom";
import { AppRoutes, Providers, createQueryClient } from "./App";
import "./index.css";
import { LangProvider } from "./i18n";
import { ThemeProvider } from "./lib/theme";

const client = createQueryClient();
// A data router, so that a page can hold a navigation (lib/unsaved.ts).
const router = createBrowserRouter([{ path: "*", element: <AppRoutes /> }]);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ThemeProvider>
      <Providers client={client}>
        <LangProvider>
          <RouterProvider router={router} />
        </LangProvider>
      </Providers>
    </ThemeProvider>
  </StrictMode>,
);
