import axios from "axios";

const api = axios.create({
    baseURL: import.meta.env.VITE_API_URL || (import.meta.env.DEV ? "http://localhost:8000" : "")
});


api.interceptors.response.use(

    response => {
        console.log("API Response:", response.status, response.data);
        return response;
    },

    error => {

        console.error(
            "API ERROR:",
            error
        );

        console.error(
            "Error response status:",
            error.response?.status
        );

        console.error(
            "Error response data:",
            error.response?.data
        );

        console.error(
            "Error message:",
            error.message
        );

        return Promise.reject(error);
    }
);

export default api;