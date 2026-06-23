import { Routes, Route } from "react-router-dom";
import Navbar from "./components/Navbar";
import Home from "./pages/Home";
import CKBDetail from "./pages/CKBDetail";
import Chat from "./pages/Chat";

export default function App() {
  return (
    <div className="min-h-screen flex flex-col">
      <Navbar />
      <main className="flex-1">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/ckb/:id" element={<CKBDetail />} />
          <Route path="/ckb/:id/chat" element={<Chat />} />
        </Routes>
      </main>
    </div>
  );
}
