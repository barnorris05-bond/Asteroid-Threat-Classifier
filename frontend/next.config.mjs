const DEFAULT_BACKEND_URL = "https://asteroid-threat-classifier-api.onrender.com";
const rawConfiguredUrl = (
  process.env.BACKEND_API_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  ""
)
  .trim()
  .replace(/\/+$/, "");
const isLocalConfigured = /^https?:\/\/(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?(?:\/|$)/i.test(
  rawConfiguredUrl,
);
const BACKEND_URL =
  rawConfiguredUrl && !(process.env.VERCEL === "1" && isLocalConfigured)
    ? rawConfiguredUrl
    : DEFAULT_BACKEND_URL;

/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  poweredByHeader: false,
  async rewrites() {
    return [
      {
        source: "/api/backend/:path*",
        destination: `${BACKEND_URL}/:path*`,
      },
    ];
  },
};

export default nextConfig;
