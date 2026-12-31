import {
    BrowserRouter,
    Routes,
    Route
} from "react-router-dom";

import Layout from "../components/Layout";
import Dashboard from "../pages/Dashboard";
import PCGPage from "../pages/PCGPage";
import ECGPage from "../pages/ECGPage";

export default function AppRoutes() {

    return (
        <BrowserRouter>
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
        </BrowserRouter>
    );
}