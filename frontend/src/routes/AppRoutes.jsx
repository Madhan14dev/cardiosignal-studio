import {
    BrowserRouter,
    HashRouter,
    Routes,
    Route
} from "react-router-dom";

import Layout from "../components/Layout";
import Dashboard from "../pages/Dashboard";
import PCGPage from "../pages/PCGPage";
import ECGPage from "../pages/ECGPage";
import { isBrowserDemo, isWalkthrough } from "../demo/mode";

const Router = isWalkthrough || isBrowserDemo ? HashRouter : BrowserRouter;

export default function AppRoutes() {

    return (
        <Router>
            <Layout>
                <Routes>
                    <Route
                        path="/"
                        element={<Dashboard />}
                    />
                    <Route
                        path="/pcg"
                        element={<PCGPage />}
                    />
                    <Route
                        path="/ecg"
                        element={<ECGPage />}
                    />
                </Routes>
            </Layout>
        </Router>
    );
}
