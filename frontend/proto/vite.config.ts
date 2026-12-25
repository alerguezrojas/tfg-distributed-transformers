import { defineConfig } from "vite";
export default defineConfig({ root: "proto", base: "./", build: { outDir: process.env.PROTO_OUT ?? "dist", emptyOutDir: true, target: "esnext" } });
