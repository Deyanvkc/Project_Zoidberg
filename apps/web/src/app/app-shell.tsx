import { Outlet } from "react-router-dom";

import { ContextBar } from "@/app/context-bar";
import { Sidebar } from "@/app/sidebar";

export function AppShell() {
  return (
    <div className="flex min-h-screen flex-col md:flex-row">
      <Sidebar />
      <div className="flex min-w-0 flex-1 flex-col">
        <ContextBar />
        <main className="flex-1 px-4 py-6 md:px-6">
          <div className="mx-auto w-full max-w-[1760px] animate-fade-in-up">
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
}
