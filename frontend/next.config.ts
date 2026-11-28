import type { NextConfig } from "next";

// Static export: FastAPI serves frontend/out and /api on one origin (no Node server, no CORS).
const nextConfig: NextConfig = {
  output: "export",
  turbopack: {
    rules: {
      "*.css": { loaders: ["@tailwindcss/turbopack"], as: "*.css" },
    },
  },
};

export default nextConfig;
