import { mount } from "svelte";
import "./app.css";
import App from "./App.svelte";
import { init } from "./lib/state.svelte.js";

const app = mount(App, { target: document.getElementById("app") });
init();

export default app;
