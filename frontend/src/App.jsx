import React, { useState, useEffect, useRef } from 'react';
import { 
  UploadCloud, 
  ChevronRight, 
  BarChart2, 
  History, 
  X, 
  Maximize2, 
  Menu
} from 'lucide-react';

function getClassColor(className) {
  const colors = {
    'resistor': '#eab308',       // Yellow (Tailwind yellow-500)
    'capacitor': '#ec4899',      // Pink/Magenta (Tailwind pink-500)
    'ic': '#ef4444',              // Red (Tailwind red-500)
    'diode': '#f97316',          // Orange (Tailwind orange-500)
    'led': '#22c55e',              // Green (Tailwind green-500)
    'transistor': '#3b82f6',       // Blue (Tailwind blue-500)
    'connector': '#06b6d4',      // Cyan (Tailwind cyan-500)
    'pads': '#71717a',         // Zinc Gray
    'pins': '#a1a1aa',         // Light Gray
    'button': '#a855f7',         // Purple
    'potentiometer': '#14b8a6',  // Teal
    'fuse': '#b91c1c',             // Dark Red
    'clock': '#0284c7',          // Sky Blue
    'buzzer': '#f43f5e',         // Rose
    'switch': '#f59e0b',         // Amber
  };
  return colors[className.toLowerCase()] || '#3b82f6';
}

export default function App() {
  // State variables
  const [imageSrc, setImageSrc] = useState(null);
  const [rawFile, setRawFile] = useState(null);
  const [fileName, setFileName] = useState("");
  const [detections, setDetections] = useState([]);
  const [originalSize, setOriginalSize] = useState([800, 600]);
  const [duration, setDuration] = useState(0);
  const [loading, setLoading] = useState(false);
  const [isBackendConnected, setIsBackendConnected] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [activeTab, setActiveTab] = useState("dashboard");
  const [history, setHistory] = useState([]);
  const [isMobileMenuOpen, setIsMobileMenuOpen] = useState(false);
  const [isLightboxOpen, setIsLightboxOpen] = useState(false);
  const [activePreviewTab, setActivePreviewTab] = useState("original");

  // Model parameters state
  const [settings, setSettings] = useState({
    conf: 0.25,
    nms: 0.45,
    useSlicing: true,
    sliceSize: 512,
    overlap: 0.25,
    device: "cpu"
  });

  // Refs
  const fileInputRef = useRef(null);

  // Zoom & Pan State for Lightbox
  const [zoom, setZoom] = useState(1.0);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });

  const handleWheel = (e) => {
    e.preventDefault();
    const zoomFactor = 0.15;
    const container = document.getElementById("lightbox-container");
    if (!container) return;
    
    const rect = container.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    
    setZoom(prevZoom => {
      let newZoom;
      if (e.deltaY < 0) {
        newZoom = Math.min(6.0, prevZoom + zoomFactor);
      } else {
        newZoom = Math.max(0.5, prevZoom - zoomFactor);
      }
      
      setPan(prevPan => ({
        x: x - (x - prevPan.x) * (newZoom / prevZoom),
        y: y - (y - prevPan.y) * (newZoom / prevZoom)
      }));
      
      return newZoom;
    });
  };

  const handleMouseDown = (e) => {
    e.preventDefault();
    setIsDragging(true);
    setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
  };

  const handleMouseMove = (e) => {
    if (!isDragging) return;
    setPan({
      x: e.clientX - dragStart.x,
      y: e.clientY - dragStart.y
    });
  };

  const handleMouseUp = () => {
    setIsDragging(false);
  };

  const handleTouchStart = (e) => {
    if (e.touches.length === 1) {
      setIsDragging(true);
      setDragStart({ x: e.touches[0].clientX - pan.x, y: e.touches[0].clientY - pan.y });
    }
  };

  const handleTouchMove = (e) => {
    if (!isDragging || e.touches.length !== 1) return;
    setPan({
      x: e.touches[0].clientX - dragStart.x,
      y: e.touches[0].clientY - dragStart.y
    });
  };

  const handleTouchEnd = () => {
    setIsDragging(false);
  };

  const resetLightboxZoom = () => {
    setZoom(1.0);
    const container = document.getElementById("lightbox-container");
    const img = document.getElementById("lightbox-image");
    if (container && img) {
      const containerWidth = container.clientWidth;
      const containerHeight = container.clientHeight;
      const imageWidth = img.clientWidth || img.naturalWidth || 800;
      const imageHeight = img.clientHeight || img.naturalHeight || 600;
      setPan({
        x: (containerWidth - imageWidth) / 2,
        y: (containerHeight - imageHeight) / 2
      });
    } else {
      setPan({ x: 0, y: 0 });
    }
  };

  const openLightbox = () => {
    setIsLightboxOpen(true);
    setTimeout(resetLightboxZoom, 50);
  };

  // Connection check on mount
  useEffect(() => {
    checkBackendConnection();
  }, []);

  const checkBackendConnection = async () => {
    try {
      // Vite proxy'si /predict istegini FastAPI'ye iletir; sunucu kapaliysa proxy 5xx doner
      const res = await fetch("/predict", { method: "OPTIONS" });
      setIsBackendConnected(res.status < 500);
    } catch (e) {
      setIsBackendConnected(false);
    }
  };

  // File select handler
  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      processUploadedFile(file);
    }
  };

  const processUploadedFile = (file) => {
    setFileName(file.name);
    setErrorMsg("");
    setRawFile(file);
    
    const reader = new FileReader();
    reader.onload = (event) => {
      setImageSrc(event.target.result);
      
      const img = new Image();
      img.onload = () => {
        setOriginalSize([img.width, img.height]);
      };
      img.src = event.target.result;
      
      setDetections([]);
      setDuration(0);
      setActivePreviewTab("original");
    };
    reader.readAsDataURL(file);
  };

  // Drag and drop handlers
  const handleDragOver = (e) => e.preventDefault();
  const handleDrop = (e) => {
    e.preventDefault();
    const file = e.dataTransfer.files[0];
    if (file) {
      processUploadedFile(file);
    }
  };

  // Run AI analysis
  const runAnalysis = async () => {
    if (!imageSrc) return;
    setLoading(true);

    const formData = new FormData();
    formData.append("file", rawFile);
    formData.append("conf", settings.conf);
    formData.append("nms", settings.nms);
    formData.append("use_slicing", settings.useSlicing);
    formData.append("slice_size", settings.sliceSize);
    formData.append("overlap", settings.overlap);

    try {
      const response = await fetch("/predict", {
          method: "POST",
          body: formData
      });

      setIsBackendConnected(true);
      if (!response.ok) {
        let msg = `Sunucu hatası (${response.status}).`;
        try { const e = await response.json(); if (e && e.detail) msg = String(e.detail); } catch (_) {}
        setDetections([]);
        setErrorMsg(msg);
        setActivePreviewTab("original");
        setLoading(false);
        return;
      }

      const data = await response.json();
      setErrorMsg("");
      setDetections(data.detections);
      setDuration(data.duration);
      setIsBackendConnected(true);
      setActivePreviewTab("analyzed");
      const newRecord = {
          time: new Date().toLocaleTimeString(),
          fileName: fileName,
          count: data.detections.length,
          avgConf: data.detections.length ? (data.detections.reduce((acc, curr) => acc + curr.confidence, 0) / data.detections.length * 100).toFixed(1) : 0,
          status: "Success"
      };
      setHistory(prev => [newRecord, ...prev].slice(0, 5));

    } catch (err) {
      // Sunucuya ulasilamadi: sahte sonuc uretmek yerine durumu acikca bildir
      setIsBackendConnected(false);
      setDetections([]);
      setErrorMsg("Tahmin sunucusuna ulaşılamadı. Önce proje klasöründe 'python server.py' çalıştırın.");
      setActivePreviewTab("original");
    }
    setLoading(false);
  };

  const filteredDetections = detections.filter(d => d.confidence >= 0.25);
  const groupedDetections = filteredDetections.reduce((acc, curr) => {
      if (!acc[curr.name]) {
          acc[curr.name] = { count: 0, scores: [] };
      }
      acc[curr.name].count += 1;
      acc[curr.name].scores.push(curr.confidence);
      return acc;
  }, {});

  const statsList = Object.entries(groupedDetections).map(([name, data]) => ({
      name,
      count: data.count,
      avgScorePct: (data.scores.reduce((a, b) => a + b, 0) / data.count * 100).toFixed(1)
  })).sort((a, b) => b.count - a.count);

  return (
    <div className="relative w-full min-h-screen flex flex-col justify-between overflow-x-hidden bg-darkBg text-white font-sans selection:bg-primaryBlue/30">
      
      {/* Background lights & pattern */}
      <div className="fixed inset-0 pointer-events-none z-0 opacity-[0.03] bg-[linear-gradient(rgba(255,255,255,.05)_1px,transparent_1px),linear-gradient(90deg,rgba(255,255,255,.05)_1px,transparent_1px)] bg-[size:40px_40px]"></div>
      <div className="fixed top-[-10%] left-[-10%] w-[60%] h-[60%] rounded-full bg-primaryBlue/10 blur-[130px] pointer-events-none z-0"></div>
      <div className="fixed bottom-[-10%] right-[-10%] w-[60%] h-[60%] rounded-full bg-accentGreen/5 blur-[130px] pointer-events-none z-0"></div>

      {/* FLOATING NAVBAR */}
      <nav className="fixed top-5 left-[5%] right-[5%] z-[999] h-16 bg-[#050505]/60 backdrop-blur-xl border border-white/10 rounded-full flex items-center justify-between px-6 md:px-10 shadow-2xl transition-all duration-300">
        <div onClick={() => window.location.reload()} className="flex items-center gap-3 cursor-pointer select-none hover:opacity-80 transition-opacity duration-200">
          <div className="px-3 h-8 rounded-full bg-gradient-to-tr from-primaryBlue to-accentGreen flex items-center justify-center font-extrabold text-[10px] tracking-[1.5px] text-black shadow-blueGlow">MEGES</div>
          <span className="text-base md:text-lg font-black tracking-[-0.5px] bg-gradient-to-r from-primaryBlue to-accentGreen bg-clip-text text-transparent drop-shadow-[0_0_15px_rgba(29,78,216,0.5)]">PCB-Vision AI</span>
        </div>
        
        <div className="hidden md:flex items-center gap-8">
          <button onClick={() => { setActiveTab("history"); window.scrollTo(0, 1000); }} className={`text-sm font-semibold transition-colors duration-200 ${activeTab === 'history' ? 'text-white' : 'text-zinc-500 hover:text-white'}`}>History</button>
          <a href="#" className="text-zinc-500 hover:text-white text-sm font-semibold transition-colors duration-200">Documentation</a>
        </div>

        <div className="flex items-center gap-4">
          <button className={`hidden md:block text-xs font-bold px-4 py-2 rounded-full border transition-all duration-300 ${isBackendConnected ? 'bg-primaryBlue/10 border-primaryBlue/30 text-primaryBlue shadow-blueGlow' : 'bg-zinc-900 border-zinc-800 text-zinc-400'}`}>
              {isBackendConnected ? "● SYSTEM ONLINE" : "● BACKEND OFFLINE"}
          </button>
          
          <button onClick={() => setIsMobileMenuOpen(!isMobileMenuOpen)} className="md:hidden p-2 text-zinc-400 hover:text-white transition-colors duration-200">
              {isMobileMenuOpen ? <X size={22} /> : <Menu size={22} />}
          </button>
        </div>
      </nav>

      {/* Mobile Drawer Overlay */}
      {isMobileMenuOpen && (
        <div className="fixed inset-0 z-[998] bg-[#050505]/95 backdrop-blur-2xl flex flex-col justify-center items-center gap-8 transition-all duration-300 md:hidden">
            <button onClick={() => { setActiveTab("history"); setIsMobileMenuOpen(false); }} className="text-2xl font-bold tracking-wide">History</button>
            <a href="#" className="text-2xl font-bold tracking-wide text-zinc-500">Documentation</a>
            <div className="h-[1px] w-20 bg-zinc-800"></div>
            <span className="text-xs font-bold text-zinc-400">{isBackendConnected ? "● SYSTEM ONLINE" : "● BACKEND OFFLINE"}</span>
        </div>
      )}

      {/* HERO BANNER SECTION */}
      <header className="w-full max-w-7xl mx-auto px-6 pt-36 md:pt-48 flex flex-col items-center text-center relative z-10">
        <div className="inline-flex items-center gap-3 px-4 py-1.5 rounded-full border border-white/5 bg-[#0b0b0d]/60 backdrop-blur-md text-xs font-medium tracking-wide mb-8 shadow-lg hover:border-white/10 transition-all duration-300 cursor-pointer">
            <span className="px-2 py-0.5 rounded-full bg-primaryBlue text-accentGreen text-[9px] font-extrabold uppercase tracking-wider shadow-blueGlow">MEGES</span>
            <span className="font-extrabold bg-gradient-to-r from-primaryBlue to-accentGreen bg-clip-text text-transparent">PCB-Vision AI</span>
        </div>

        <h1 className="text-4xl md:text-7xl font-extrabold leading-[1.05] tracking-[-2.5px] max-w-4xl mb-6">
            Decode Every Component. <br className="hidden md:inline" />
            <span className="serif-italic font-normal text-primaryBlue underline decoration-white/5 decoration-dashed shadow-neonBlue">Next-Gen</span> Hardware Intelligence.
        </h1>

        <p className="text-sm md:text-lg text-zinc-400 max-w-2xl leading-relaxed mb-12">
            PCB-Vision detects and maps 22 classes of electronic components on high-resolution PCB images using YOLOv8 with sliced inference (SAHI).
        </p>

        {/* CTA Controls Panel */}
        <div className="w-full max-w-3xl flex flex-col md:flex-row gap-5 items-stretch md:items-center justify-center mb-16 px-4">
            <div 
                onClick={() => fileInputRef.current.click()} 
                onDragOver={handleDragOver}
                onDrop={handleDrop}
                className="flex-1 min-h-[56px] border border-dashed border-white/10 hover:border-primaryBlue/50 hover:bg-[#0a1128]/40 rounded-xl flex items-center justify-center gap-3 cursor-pointer transition-all duration-300 px-6 py-4 shadow-blueGlow group"
            >
                <UploadCloud size={20} className="text-primaryBlue group-hover:scale-110 transition-transform duration-200" />
                <span className="text-sm font-semibold tracking-wide text-zinc-300 group-hover:text-white">
                    {fileName ? fileName : "Upload PCB Image"}
                </span>
                <input 
                    ref={fileInputRef} 
                    type="file" 
                    accept="image/*" 
                    onChange={handleFileChange} 
                    className="hidden" 
                />
            </div>

            <button 
                onClick={runAnalysis}
                disabled={!imageSrc || loading}
                className="md:w-56 h-[56px] bg-[#0b0b0d] hover:bg-accentGreen border border-accentGreen/40 hover:border-accentGreen hover:text-black font-bold tracking-wider rounded-xl transition-all duration-300 shadow-greenGlow hover:shadow-lg disabled:opacity-40 disabled:pointer-events-none flex items-center justify-center gap-2"
            >
                {loading ? (
                    <span className="w-5 h-5 rounded-full border-2 border-zinc-600 border-t-white animate-spin"></span>
                ) : (
                    <>
                        <span>ANALYZE IMAGE</span>
                        <ChevronRight size={16} />
                    </>
                )}
            </button>
        </div>
      </header>



      {/* DUAL COLUMN MAIN DASHBOARD CONTAINER */}
      {imageSrc && (
        <main className="w-full max-w-7xl mx-auto px-6 mb-16 relative z-10">
            <div className="grid grid-cols-1 lg:grid-cols-[1.3fr_1fr] gap-8 items-start">
                
                {/* LEFT COLUMN: VISUAL INSPECTION PREVIEW CONTAINER */}
                <section className="bg-[#0b0b0d]/80 border border-white/5 rounded-3xl p-6 md:p-8 shadow-2xl relative">
                    <div className="flex flex-col sm:flex-row justify-between items-center gap-4 mb-6">
                        {/* Sliding MEGES-style Segmented Control */}
                        <div
                            className="relative flex select-none"
                            style={{
                                background: 'rgba(29,78,216,0.08)',
                                border: '1px solid rgba(29,78,216,0.25)',
                                borderRadius: '9999px',
                                padding: '4px',
                                backdropFilter: 'blur(12px)',
                                WebkitBackdropFilter: 'blur(12px)',
                                boxShadow: '0 0 20px rgba(29,78,216,0.15)',
                            }}
                        >
                            {/* Sliding gradient pill */}
                            <div
                                style={{
                                    position: 'absolute',
                                    top: '4px',
                                    bottom: '4px',
                                    left: '4px',
                                    borderRadius: '9999px',
                                    background: 'linear-gradient(135deg, #1d4ed8, #06b6d4)',
                                    boxShadow: '0 0 16px rgba(29,78,216,0.5)',
                                    transition: 'transform 0.4s cubic-bezier(0.34,1.4,0.64,1), width 0.4s cubic-bezier(0.34,1.4,0.64,1)',
                                    zIndex: 0,
                                    // Derive pill width from approx char count; exact sizing done via JS in HTML version
                                    width: activePreviewTab === 'original' ? '132px' : '188px',
                                    transform: activePreviewTab === 'analyzed' && detections.length > 0
                                        ? 'translateX(136px)'
                                        : 'translateX(0)',
                                }}
                            />
                            {/* PCB GÖRÜNTÜSÜ */}
                            <button
                                onClick={() => setActivePreviewTab("original")}
                                style={{
                                    position: 'relative', zIndex: 1,
                                    height: '32px', padding: '0 20px',
                                    borderRadius: '9999px',
                                    fontWeight: 800, fontSize: '10px', letterSpacing: '0.15em',
                                    background: 'transparent', border: 'none',
                                    cursor: 'pointer', whiteSpace: 'nowrap',
                                    color: activePreviewTab === 'original' ? '#000' : 'rgba(161,161,170,0.8)',
                                    transition: 'color 0.3s ease',
                                }}
                            >
                                PCB GÖRÜNTÜSÜ
                            </button>
                            {/* PCB ANALİZ GÖRÜNTÜSÜ */}
                            <button
                                onClick={() => detections.length > 0 && setActivePreviewTab("analyzed")}
                                style={{
                                    position: 'relative', zIndex: 1,
                                    height: '32px', padding: '0 20px',
                                    borderRadius: '9999px',
                                    fontWeight: 800, fontSize: '10px', letterSpacing: '0.15em',
                                    background: 'transparent', border: 'none',
                                    cursor: detections.length === 0 ? 'not-allowed' : 'pointer',
                                    whiteSpace: 'nowrap',
                                    opacity: detections.length === 0 ? 0.4 : 1,
                                    color: activePreviewTab === 'analyzed' && detections.length > 0 ? '#000' : 'rgba(161,161,170,0.8)',
                                    transition: 'color 0.3s ease, opacity 0.3s ease',
                                }}
                            >
                                PCB ANALİZ GÖRÜNTÜSÜ
                            </button>
                        </div>
                        <span className="text-xs font-semibold text-zinc-500">
                            Ölçek: {originalSize[0]}x{originalSize[1]} px
                        </span>
                    </div>

                    <div className="relative border border-white/5 rounded-2xl overflow-hidden bg-black flex justify-center items-center shadow-inner group min-h-[300px]">
                        {/* Perfect alignment wrapper */}
                        <div className="relative inline-block max-w-full">
                            <img onDoubleClick={openLightbox} src={imageSrc} className="max-w-full max-h-[550px] w-auto h-auto block rounded-2xl cursor-pointer" style={{ imageRendering: 'high-quality', WebkitImageRendering: 'optimize-contrast' }} alt="PCB Preview" />
                            
                            <svg 
                                className="absolute top-0 left-0 w-full h-full pointer-events-none"
                                viewBox={`0 0 ${originalSize[0]} ${originalSize[1]}`}
                                style={{
                                    transition: "opacity 0.4s cubic-bezier(0.16, 1, 0.3, 1), transform 0.4s cubic-bezier(0.16, 1, 0.3, 1)",
                                    opacity: activePreviewTab === "analyzed" ? 1 : 0,
                                    transform: activePreviewTab === "analyzed" ? "scale(1)" : "scale(0.99)"
                                }}
                            >
                                {detections.map((det, idx) => {
                                    const [x1, y1, x2, y2] = det.box;
                                    const color = getClassColor(det.name);
                                    return (
                                        <g key={idx}>
                                            <rect 
                                                x={x1} y={y1} width={x2 - x1} height={y2 - y1}
                                                fill={color}
                                                fillOpacity="0.08"
                                                stroke={color}
                                                strokeOpacity="0.60"
                                                strokeWidth="2"
                                                rx="2"
                                            />
                                            <rect 
                                                x={x1} y={y1 - 20} width={det.name.length * 7 + 38} height={18}
                                                fill="rgba(15, 15, 17, 0.60)"
                                                stroke={color}
                                                strokeWidth="1.2"
                                                strokeOpacity="0.50"
                                                rx="4"
                                            />
                                            <text 
                                                x={x1 + 6} y={y1 - 7} fill={color}
                                                fontSize="9.5" fontWeight="bold" fontFamily="Inter"
                                            >
                                                {det.name.toUpperCase()} {(det.confidence * 100).toFixed(0)}%
                                            </text>
                                        </g>
                                    );
                                })}
                            </svg>
                        </div>

                        <button 
                            onClick={openLightbox}
                            className="absolute bottom-4 right-4 bg-black/80 hover:bg-white hover:text-black border border-white/10 p-3 rounded-full opacity-0 group-hover:opacity-100 transition-all duration-300 cursor-pointer shadow-lg z-10"
                        >
                            <Maximize2 size={16} />
                        </button>
                    </div>
                </section>

                {/* RIGHT COLUMN: COMPACT METRIC CARDS */}
                <section className="flex flex-col gap-6 w-full">
                    <div className="bg-[#0b0b0d]/80 border border-white/5 rounded-3xl p-6 md:p-8 shadow-2xl">
                        <h2 className="text-sm md:text-base font-extrabold tracking-wide mb-6 flex items-start gap-2 leading-snug">
                            <BarChart2 size={16} className="text-accentGreen mt-0.5 shrink-0" />
                            <span className="bg-gradient-to-r from-primaryBlue to-accentGreen bg-clip-text text-transparent">KOMPONENT SAYI DETAYLARI</span>
                        </h2>

                        {errorMsg ? (
                            <div className="text-center py-16 text-red-400 text-sm">{errorMsg}</div>
                        ) : detections.length === 0 ? (
                            <div className="text-center py-16 text-zinc-500 text-sm">
                                Görseli taramak için yukarıdaki "ANALYZE IMAGE" butonuna basın.
                            </div>
                        ) : statsList.length === 0 ? (
                            <div className="text-center py-10 text-zinc-500 text-sm">
                                %60+ güven skoruna sahip bileşen bulunamadı.
                            </div>
                        ) : (
                            <div className="flex flex-col gap-3">
                                {statsList.map((stat, idx) => {
                                    const color = getClassColor(stat.name);
                                    return (
                                        <div key={idx} className="bg-[#131b35]/80 border border-white/5 rounded-2xl p-5 hover:border-white/10 transition-all duration-200" style={{ borderLeft: `3px solid ${color}` }}>
                                            <div className="flex justify-between items-center mb-3">
                                                <span className="text-sm font-extrabold tracking-wider flex items-center gap-2">
                                                    <span className="w-2 h-2 rounded-full" style={{ backgroundColor: color }}></span>
                                                    <span style={{ color: color }}>{stat.name.toUpperCase()}</span>
                                                </span>
                                                <span className="text-sm font-bold text-zinc-100 bg-white/5 px-3 py-1 rounded-md border border-white/5">{stat.count} adet</span>
                                            </div>
                                            <div className="flex justify-between items-center text-xs text-zinc-400 mb-2">
                                                <span>Ortalama Güven Skoru</span>
                                                <span>%{stat.avgScorePct}</span>
                                            </div>
                                            <div className="w-full h-[4px] bg-zinc-800 rounded-full overflow-hidden">
                                                <div className="h-full rounded-full" style={{ width: `${stat.avgScorePct}%`, backgroundColor: color }}></div>
                                            </div>
                                        </div>
                                    );
                                })}
                            </div>
                        )}
                    </div>
                    
                    {detections.length > 0 && (
                        <div className="grid grid-cols-2 gap-4">
                            <div className="bg-[#0b0b0d]/80 border border-white/5 rounded-2xl p-5 text-center">
                                <span className="text-xs font-bold text-zinc-500 block mb-1">TÜM TESPİTLER</span>
                                <span className="text-3xl font-extrabold text-white">{detections.length}</span>
                            </div>
                            <div className="bg-[#0b0b0d]/80 border border-white/5 rounded-2xl p-5 text-center">
                                <span className="text-xs font-bold text-zinc-500 block mb-1">ÇIKARIM HIZI</span>
                                <span className="text-3xl font-extrabold text-white">{duration}s</span>
                            </div>
                        </div>
                    )}
                </section>

            </div>
        </main>
      )}

      {/* HISTORY TABLE SECTION */}
      <section id="history-section" className="w-full max-w-7xl mx-auto px-6 mb-24 relative z-10">
        <div className="bg-[#0b0b0d]/80 border border-white/5 rounded-3xl p-6 md:p-8 shadow-2xl">
            <div className="flex justify-between items-center mb-6">
                <h2 className="text-lg font-extrabold tracking-wide flex items-center gap-2">
                    <History size={18} className="text-primaryBlue" />
                    <span className="bg-gradient-to-r from-primaryBlue to-accentGreen bg-clip-text text-transparent">ALGILAMA GEÇMİŞİ</span>
                </h2>
                <button 
                    onClick={() => setHistory([])}
                    className="text-[10px] md:text-xs font-bold px-4 py-2 rounded-full border border-red-500/30 bg-red-500/10 text-red-400 hover:bg-red-500 hover:text-black transition-all duration-300 shadow-md cursor-pointer"
                >
                    GEÇMİŞİ TEMİZLE
                </button>
            </div>

            {history.length > 0 ? (
                <div className="w-full overflow-x-auto">
                    <table className="w-full border-collapse text-zinc-400">
                        <thead>
                            <tr className="text-zinc-500 text-xs tracking-wider border-b border-white/8 text-left bg-zinc-900/30">
                                <th className="p-4 font-semibold">ZAMAN</th>
                                <th className="p-4 font-semibold">GÖRSEL ADI</th>
                                <th className="p-4 font-semibold">TESPİT SAYISI</th>
                                <th className="p-4 font-semibold">ORTALAMA GÜVEN</th>
                                <th className="p-4 font-semibold">DURUM</th>
                            </tr>
                        </thead>
                        <tbody>
                            {history.map((record, idx) => (
                                <tr key={idx} className="border-b border-white/3 hover:bg-white/1">
                                    <td className="p-4 text-xs">{record.time}</td>
                                    <td className="p-4 font-semibold text-white text-sm">{record.fileName}</td>
                                    <td className="p-4 text-sm">{record.count} adet</td>
                                    <td className="p-4 text-sm">%{record.avgConf}</td>
                                    <td className="p-4">
                                        <span className="px-3 py-1 rounded-full text-xs font-semibold bg-white/10 text-white border border-white/15">
                                            {record.status}
                                        </span>
                                    </td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            ) : (
                <div className="text-center py-12 text-zinc-500 text-sm">
                    Henüz tarama gerçekleştirilmedi.
                </div>
            )}
        </div>
      </section>

         {isLightboxOpen && (
        <div className="fixed inset-0 z-[99999] bg-[#050505]/95 backdrop-blur-md flex flex-col justify-center items-center p-4">
            <button 
                onClick={() => setIsLightboxOpen(false)} 
                className="absolute top-6 right-6 bg-white/5 hover:bg-white hover:text-black border border-white/10 p-3 rounded-full transition-all duration-300 cursor-pointer shadow-lg z-[999999]"
            >
                <X size={20} />
            </button>
            <div 
                id="lightbox-container"
                className="relative max-w-full max-h-[85vh] border border-white/5 rounded-2xl overflow-hidden bg-black shadow-2xl cursor-grab select-none"
                style={{ width: '100%', height: '80vh' }}
                onWheel={handleWheel}
                onMouseDown={handleMouseDown}
                onMouseMove={handleMouseMove}
                onMouseUp={handleMouseUp}
                onMouseLeave={handleMouseUp}
                onTouchStart={handleTouchStart}
                onTouchMove={handleTouchMove}
                onTouchEnd={handleTouchEnd}
            >
                {/* Wrapper for Zoom & Pan transforms */}
                <div 
                    id="lightbox-zoom-wrapper"
                    className="absolute top-0 left-0 origin-top-left"
                    style={{
                        transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                        transformOrigin: '0 0'
                    }}
                >
                    <img id="lightbox-image" src={imageSrc} className="max-w-full max-h-[80vh] w-auto h-auto block pointer-events-none" style={{ imageRendering: 'high-quality', WebkitImageRendering: 'optimize-contrast' }} alt="PCB Zoomed" />
                    <svg 
                        className="absolute top-0 left-0 w-full h-full pointer-events-none"
                        viewBox={`0 0 ${originalSize[0]} ${originalSize[1]}`}
                    >
                        {detections.map((det, idx) => {
                            const [x1, y1, x2, y2] = det.box;
                            const color = getClassColor(det.name);
                            return (
                                <g key={idx}>
                                    <rect 
                                        x={x1} y={y1} width={x2 - x1} height={y2 - y1}
                                        fill={color}
                                        fillOpacity="0.08"
                                        stroke={color}
                                        strokeOpacity="0.60"
                                        strokeWidth="2"
                                        rx="2"
                                    />
                                    <rect 
                                        x={x1} y={y1 - 20} width={det.name.length * 7 + 38} height={18}
                                        fill="rgba(15, 15, 17, 0.60)"
                                        stroke={color}
                                        strokeWidth="1.2"
                                        strokeOpacity="0.50"
                                        rx="4"
                                    />
                                    <text 
                                        x={x1 + 6} y={y1 - 7} fill={color}
                                        fontSize="9.5" fontWeight="bold" fontFamily="Inter"
                                    >
                                        {det.name.toUpperCase()} {(det.confidence * 100).toFixed(0)}%
                                    </text>
                                </g>
                            );
                        })}
                    </svg>
                </div>
            </div>
            <div className="text-zinc-500 text-xs font-semibold mt-4 tracking-wider uppercase">MOUSE WHEEL TO ZOOM — CLICK & DRAG TO PAN — PRESS ESC TO CLOSE</div>
        </div>
      )}

      {/* CORE FOOTER */}
      <footer className="w-full border-t border-white/5 py-8 flex flex-col items-center justify-center gap-2 relative z-10">
          <span className="text-[10px] md:text-xs font-bold text-zinc-600 tracking-[1.5px]">
              Designed and Developed by MEGES Founder Emirhan Budak — All Rights Reserved
          </span>
      </footer>

    </div>
  );
}

