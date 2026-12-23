/** @type {import('next').NextConfig} */
const apiUrl = process.env.API_URL || "http://localhost:8000";

const nextConfig = {
  output: "standalone",
  // The browser only ever talks to this app; /api/* is proxied to the FastAPI backend,
  // so there is no CORS setup and the backend URL never reaches the client.
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${apiUrl}/api/:path*` }];
  },
};

export default nextConfig;
