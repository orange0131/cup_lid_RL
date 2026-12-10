import { mount } from 'svelte';
import App from './src/App.svelte';
import './style.css';

mount(App, { target: document.getElementById('app')! });
