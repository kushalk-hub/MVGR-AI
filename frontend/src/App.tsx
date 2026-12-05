import { useEffect, useState } from 'react'
import LandingPage from './pages/LandingPage'
import DashboardPage from './pages/DashboardPage'

// Tiny hash router: "#/dashboard" opens the dashboard, anything else is the landing page.
export default function App() {
  const [hash, setHash] = useState(location.hash)
  useEffect(() => { const f = () => setHash(location.hash); addEventListener('hashchange', f); return () => removeEventListener('hashchange', f) }, [])
  return hash.startsWith('#/dashboard') ? <DashboardPage /> : <LandingPage />
}
