import { useState } from 'react'
import { motion } from 'framer-motion'
import { ArrowRight, Menu, X } from 'lucide-react'

export const Logo = () => (
  <svg viewBox="0 0 40 40" className="h-9 w-9 text-violet" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
    <path d="M20 9v6M20 25v6M9 14l6 4M31 14l-6 4M9 26l6-4M31 26l-6-4" />
    {[[20,20,5],[20,6,3.5],[20,34,3.5],[7,13,3.5],[33,13,3.5],[7,27,3.5],[33,27,3.5]].map(([x,y,r],i)=><circle key={i} cx={x} cy={y} r={r} fill={i===0?'currentColor':'#E9D5FF'} />)}
  </svg>
)
const links = ['Home', 'Features', 'Research', 'How It Works', 'About']
const href = (l: string) => `#${l.toLowerCase().replace(/ /g, '-')}`

export default function Navbar() {
  const [open, setOpen] = useState(false)
  return (
    <motion.header initial={{ opacity: 0, y: -16 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: .6 }} className="relative z-30">
      <div className="flex items-center justify-between">
        <a href="#home" className="flex items-center gap-2.5 text-[26px] font-extrabold tracking-tight"><Logo />MVGR-AI</a>
        <nav className="hidden items-center gap-2 lg:flex">
          {links.map((l, i) => (
            <a key={l} href={href(l)} className={`rounded-full px-6 py-2.5 text-[17px] font-semibold transition hover:bg-white/60 ${i === 0 ? 'bg-lilac/80 text-violet' : ''}`}>{l}</a>
          ))}
        </nav>
        <motion.a whileHover={{ scale: 1.04 }} whileTap={{ scale: .97 }} href="#/dashboard" className="hidden items-center gap-2 rounded-full bg-[#1a0b3d] px-7 py-3.5 text-[17px] font-semibold text-white shadow-lg shadow-violet/20 sm:inline-flex">Get Started <ArrowRight size={19} /></motion.a>
        <button aria-label="Menu" onClick={() => setOpen(!open)} className="rounded-full bg-white/70 p-2.5 backdrop-blur lg:hidden">{open ? <X /> : <Menu />}</button>
      </div>
      {open && (
        <div className="mt-3 flex flex-col gap-1 rounded-3xl bg-white/80 p-3 backdrop-blur-xl lg:hidden">
          {links.map(l => <a key={l} onClick={() => setOpen(false)} href={href(l)} className="rounded-2xl px-4 py-3 font-semibold hover:bg-lilac/60">{l}</a>)}
          <a href="#/dashboard" className="mt-1 rounded-2xl bg-[#1a0b3d] px-4 py-3 text-center font-semibold text-white">Get Started →</a>
        </div>
      )}
    </motion.header>
  )
}
